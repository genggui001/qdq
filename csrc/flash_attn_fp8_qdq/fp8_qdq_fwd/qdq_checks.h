// Copyright (c) 2026. All rights reserved.
#pragma once
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

inline void check_tensor_qdq264(const torch::Tensor &x, const torch::Tensor &q,
                         at::ScalarType dtype, const char *name) {
    TORCH_CHECK(x.is_cuda() && x.device() == q.device() && x.scalar_type() == dtype
                && x.is_contiguous(), name, " must be contiguous on the Q device with the expected dtype");
}

inline void check_qdq264_inputs(const torch::Tensor &q, const torch::Tensor &k,
        const torch::Tensor &v, const torch::Tensor &qs, const torch::Tensor &ks,
        const torch::Tensor &vs, const std::optional<torch::Tensor> &cq,
        const std::optional<torch::Tensor> &ck, int batch, int maxq, int maxk,
        double scale) {
    check_tensor_qdq264(q, q, at::kBFloat16, "Q");
    check_tensor_qdq264(k, q, at::kBFloat16, "K");
    check_tensor_qdq264(v, q, at::kBFloat16, "V");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.sizes() == k.sizes()
                && q.size(2) == HD264 && k.size(2) == HD264
                && q.size(1) > 0 && k.size(1) > 0 && q.size(1) % k.size(1) == 0,
                "Expected flattened BF16 QKV with D=HD264 and valid GQA heads");
    const auto *props = at::cuda::getDeviceProperties(q.get_device());
    TORCH_CHECK(props->major == 8 && props->minor == 0, "QDQ CUDA kernels require SM80");
    for (const auto &s : {qs, ks, vs}) {
        check_tensor_qdq264(s, q, at::kFloat, "scale");
        TORCH_CHECK(s.numel() == 1, "Expected scalar descales");
    }
    TORCH_CHECK(batch > 0 && maxq >= 0 && maxk >= 0 && std::isfinite(scale) && scale > 0,
                "Invalid sequence dimensions or softmax scale");
    TORCH_CHECK(cq.has_value() == ck.has_value(), "Both cumulative lengths are required");
    if (cq.has_value()) {
        for (const auto &cu : {*cq, *ck}) {
            check_tensor_qdq264(cu, q, at::kInt, "cu_seqlens");
            TORCH_CHECK(cu.dim() == 1 && cu.numel() == batch + 1, "Invalid cumulative length shape");
        }
    } else {
        TORCH_CHECK(q.size(0) == int64_t(batch) * maxq && k.size(0) == int64_t(batch) * maxk,
                    "Invalid dense sequence shape");
    }
    // Scale values and cumulative-length values are checked on-device by the
    // caller's quantization kernel, before this private entry point is launched.
}

inline void check_stats_qdq264(const torch::Tensor &q, const torch::Tensor &lse,
                        const torch::Tensor &hist, int maxk, int logical_n) {
    check_tensor_qdq264(lse, q, at::kFloat, "LSE");
    check_tensor_qdq264(hist, q, at::kFloat, "history");
    TORCH_CHECK(lse.numel() == q.size(0) * q.size(1), "Invalid LSE size");
    TORCH_CHECK(hist.numel() == int64_t((maxk + logical_n - 1) / logical_n) * q.size(0) * q.size(1),
                "Invalid maximum history size");
}
