#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <climits>
#include <cmath>
#include <optional>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include "qdq_dkv_batch.h"

namespace {
// CUDA function attributes are device-specific. First use is serialized, while
// launch state and tensors remain local to each call and its current stream.
void initialize(int device) {
    static std::mutex mutex;
    static std::map<int, std::shared_ptr<std::once_flag>> states;
    std::shared_ptr<std::once_flag> flag;
    {
        std::lock_guard<std::mutex> lock(mutex);
        auto& value = states[device];
        if (!value) value = std::make_shared<std::once_flag>();
        flag = value;
    }
    std::call_once(*flag, [] { C10_CUDA_CHECK(qdq_dkv_batch_initialize()); });
}

void check(const at::Tensor& x, const at::Tensor& q, at::ScalarType dtype, const char* name) {
    TORCH_CHECK(x.is_cuda() && x.device() == q.device(), name, " must be on the Q device");
    TORCH_CHECK(x.scalar_type() == dtype && x.is_contiguous(), name, " has invalid dtype or strides");
}

void backward_dkv(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                  const at::Tensor& dout, const at::Tensor& qs, const at::Tensor& ks,
                  const at::Tensor& vs, const at::Tensor& metadata, const at::Tensor& history,
                  const at::Tensor& dk, const at::Tensor& dv,
                  const std::optional<at::Tensor>& cu_q, const std::optional<at::Tensor>& cu_k,
                  int64_t batch, int64_t maxq, int64_t maxk, double scale, bool head_first) {
    TORCH_CHECK(q.is_cuda(), "Q must be CUDA");
    c10::cuda::CUDAGuard guard(q.device());
    auto* properties = at::cuda::getDeviceProperties(q.get_device());
    TORCH_CHECK(properties->major == 8 && properties->minor == 0, "dKV requires SM80");
    for (const auto* t : {&q, &k, &v, &dout}) {
        check(*t, q, at::kBFloat16, "Q/K/V/dout");
        TORCH_CHECK(t->dim() == 3 && t->size(2) == 128, "dKV requires rank3 D128 inputs");
        TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                    "Q/K/V/dout must have 16-byte aligned storage");
    }
    TORCH_CHECK(k.sizes() == v.sizes() && q.sizes() == dout.sizes(), "Q/dout or K/V shape mismatch");
    const auto qn = q.size(0), kn = k.size(0), hq = q.size(1), hk = k.size(1);
    TORCH_CHECK(qn > 0 && kn > 0 && qn < INT_MAX/2-256 && kn < INT_MAX/2-256,
                "Unsupported dKV lengths");
    TORCH_CHECK(hq > 0 && hk > 0 && hq <= 65535 && hq % hk == 0, "Invalid dKV heads");
    TORCH_CHECK(batch > 0 && batch <= 65535, "Invalid dKV batch size");
    TORCH_CHECK(maxq >= 0 && maxk > 0 && maxq < INT_MAX/2-256 && maxk < INT_MAX/2-256, "Invalid dKV maximum lengths");
    TORCH_CHECK(!head_first || ((maxk+223)/224)*4 <= 65535, "Head-first grid exceeds CUDA limit");
    TORCH_CHECK(std::isfinite(scale) && scale > 0 && std::isfinite(float(scale)), "Invalid softmax scale");
    TORCH_CHECK(cu_q.has_value() == cu_k.has_value(), "Both prefix tensors are required together");
    if (cu_q.has_value()) {
        for (const auto* t : {&cu_q.value(), &cu_k.value()}) {
            check(*t,q,at::kInt,"prefix");
            TORCH_CHECK(t->dim()==1 && t->numel()==batch+1, "Invalid prefix tensor shape");
        }
    } else {
        TORCH_CHECK(qn==batch*maxq && kn==batch*maxk, "Dense batch dimensions do not match token totals");
    }
    for (const auto* t : {&qs, &ks, &vs}) {
        check(*t, q, at::kFloat, "scale");
        TORCH_CHECK(t->numel() == 1, "Each scale must contain one FP32 value");
    }
    check(metadata, q, at::kFloat, "metadata");
    TORCH_CHECK(metadata.dim() == 3 && metadata.size(0) == hq && metadata.size(1) == qn
                && metadata.size(2) == 2, "Invalid packed metadata shape");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(metadata.data_ptr()) % 8 == 0,
                "Packed metadata must have 8-byte aligned storage");
    check(history, q, at::kFloat, "history");
    TORCH_CHECK(history.dim() == 3 && history.size(0) >= (maxk+223)/224
                && history.size(1) == hq && history.size(2) == qn, "Invalid history shape");
    for (const auto* t : {&dk, &dv}) {
        check(*t, q, at::kFloat, "dK/dV partial");
        TORCH_CHECK(t->dim() == 3 && t->size(0) == kn && t->size(1) == hq
                    && t->size(2) == 128, "Invalid dK/dV partial shape");
    }
    // The public quantizer already asynchronously validates scales and the
    // prefix sums, token totals and max lengths. No device-to-host read here.
    initialize(q.get_device());
    C10_CUDA_CHECK(qdq_dkv_batch_launch(q.data_ptr(), k.data_ptr(), v.data_ptr(), dout.data_ptr(),
        qs.data_ptr<float>(), ks.data_ptr<float>(), vs.data_ptr<float>(),
        metadata.data_ptr<float>(), history.data_ptr<float>(), dk.data_ptr<float>(), dv.data_ptr<float>(),
        cu_q.has_value() ? cu_q->data_ptr<int>() : nullptr,
        cu_k.has_value() ? cu_k->data_ptr<int>() : nullptr,
        int(qn), int(kn), int(maxq), int(maxk), int(batch), int(hq), int(hk), float(scale), head_first,
        at::cuda::getCurrentCUDAStream(q.get_device())));
}

std::map<std::string, int> resources(const at::Tensor& device_anchor, bool head_first) {
    TORCH_CHECK(device_anchor.is_cuda(), "CUDA anchor required");
    c10::cuda::CUDAGuard guard(device_anchor.device());
    initialize(device_anchor.get_device());
    QdqDkvBatchResources info;
    C10_CUDA_CHECK(qdq_dkv_batch_resources(head_first, &info));
    return {{"registers", info.registers}, {"local_bytes", info.local_bytes},
            {"static_shared", info.static_shared}, {"max_dynamic_shared", info.max_dynamic_shared},
            {"active_blocks", info.active_blocks}, {"threads", 128}, {"launch_shared", 74752}};
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("backward_dkv", &backward_dkv, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("resources", &resources, pybind11::call_guard<pybind11::gil_scoped_release>());
}
