#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash.h"
#include "qdq_checks.h"
#include "qdq_fwd_kernel.h"

struct Qdq264Params : public FLASH_NAMESPACE::Flash_fwd_params {
    const float *q_scale, *k_scale, *v_scale;
    float *output_f32, *history;
};

template<int BM, int NW, bool CAUSAL>
__global__ void qdq264_forward_kernel(const Qdq264Params input) {
    Qdq264Params params = input;
    params.scale_softmax = __fmul_rn(__fmul_rn(*params.q_scale, *params.k_scale), params.scale_softmax);
    params.scale_softmax_log2 = params.scale_softmax * float(M_LOG2E);
    using Traits = Flash_fwd_kernel_traits<HD264, BM, LN264, NW, QREG264, SHARE264, cutlass::bfloat16_t>;
    // Group heads for K/V cache reuse and issue the longest causal rows first.
    const int bidb = blockIdx.z;
    const int bidh = blockIdx.x;
    const int m = (params.seqlen_q + BM - 1) / BM - 1 - blockIdx.y;
    FLASH_NAMESPACE::compute_qdq264_attn_1rowblock<Traits, false, CAUSAL, false, false, false, true, false, false>(
        params, bidb, bidh, m);
}

template<int BM, int NW, bool CAUSAL>
void launch_qdq264(const Qdq264Params &params, cudaStream_t stream) {
    using Traits = Flash_fwd_kernel_traits<HD264, BM, LN264, NW, QREG264, SHARE264, cutlass::bfloat16_t>;
    static_assert(LN264 % (NW * 32 / (HD264 % 64 == 0 ? 8 : 4)) == 0, "Logical N must fit the FA2 gmem-copy row tile");
    auto fn = qdq264_forward_kernel<BM,NW,CAUSAL>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, Traits::kSmemSize));
    dim3 grid(params.h, (params.seqlen_q + BM - 1) / BM, params.b);
    fn<<<grid, NW * 32, Traits::kSmemSize, stream>>>(params);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void qdq264_cuda_forward(torch::Tensor q, torch::Tensor k, torch::Tensor v,
             torch::Tensor qs, torch::Tensor ks, torch::Tensor vs,
             std::optional<torch::Tensor> cq, std::optional<torch::Tensor> ck,
             torch::Tensor out, torch::Tensor out32, torch::Tensor lse, torch::Tensor hist,
             int batch, int maxq, int maxk, double scale, bool causal, bool train, int bm) {
    c10::cuda::CUDAGuard guard(q.device());
    check_qdq264_inputs(q,k,v,qs,ks,vs,cq,ck,batch,maxq,maxk,scale);
    check_tensor_qdq264(out,q,at::kBFloat16,"output");
    TORCH_CHECK(out.sizes()==q.sizes(),"Invalid output size");
    check_tensor_qdq264(lse,q,at::kFloat,"LSE");
    TORCH_CHECK(lse.numel()==q.size(0)*q.size(1),"Invalid LSE size");
    TORCH_CHECK(bm==BM264,"CUDA QDQ requires BM=BM264");
    if(train) {
        check_tensor_qdq264(out32,q,at::kFloat,"FP32 output");
        TORCH_CHECK(out32.sizes()==q.sizes(),"Invalid FP32 output size");
        check_stats_qdq264(q,lse,hist,maxk,LN264);
    }
    Qdq264Params p{};
    p.q_ptr=q.data_ptr(); p.k_ptr=k.data_ptr(); p.v_ptr=v.data_ptr();
    p.o_ptr=out.data_ptr(); p.softmax_lse_ptr=lse.data_ptr();
    p.q_scale=qs.data_ptr<float>(); p.k_scale=ks.data_ptr<float>(); p.v_scale=vs.data_ptr<float>();
    p.output_f32=train?out32.data_ptr<float>():nullptr;
    p.history=train?hist.data_ptr<float>():nullptr;
    p.h=q.size(1); p.h_k=k.size(1); p.h_h_k_ratio=p.h/p.h_k;
    p.d=p.d_rounded=HD264; p.b=batch; p.seqlen_q=maxq; p.seqlen_k=maxk; p.total_q=q.size(0);
    p.seqlen_q_rounded=(maxq+BM264-1)/BM264*BM264; p.seqlen_k_rounded=(maxk+LN264-1)/LN264*LN264;
    p.q_row_stride=p.o_row_stride=p.h*HD264;
    p.k_row_stride=p.v_row_stride=p.h_k*HD264;
    p.q_head_stride=p.k_head_stride=p.v_head_stride=p.o_head_stride=HD264;
    p.q_batch_stride=p.o_batch_stride=maxq*p.q_row_stride;
    p.k_batch_stride=p.v_batch_stride=maxk*p.k_row_stride;
    p.cu_seqlens_q=cq.has_value()?cq->data_ptr<int>():nullptr;
    p.cu_seqlens_k=ck.has_value()?ck->data_ptr<int>():nullptr;
    p.is_seqlens_k_cumulative=true; p.unpadded_lse=true;
    p.scale_softmax=scale; p.is_bf16=true; p.is_causal=causal;
    p.window_size_left=-1; p.window_size_right=causal?0:-1;
    p.p_dropout=1.0f; p.rp_dropout=1.0f;
    if(q.numel()==0) return;
    auto stream=at::cuda::getCurrentCUDAStream();
    if(causal) launch_qdq264<BM264,NW264,true>(p,stream); else launch_qdq264<BM264,NW264,false>(p,stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &qdq264_cuda_forward); }
