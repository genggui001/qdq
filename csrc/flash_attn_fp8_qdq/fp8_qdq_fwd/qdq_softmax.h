// SM80 D192 FP8-QDQ softmax. Based on FlashAttention softmax.h (Tri Dao, 2024).
// Preserve current Triton fallback score/exp ordering; row reduction topology
// is explicitly a numerical change requiring independent qualification.
#pragma once
#include "softmax.h"
namespace FLASH_NAMESPACE {
__forceinline__ __device__ float exp2_qdq264(float x) {
    float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
// Static expression tree: avoids dynamically indexed local arrays while
// preserving the generic warp reduction's exact FP32 addition order.
template<int Step, int Offset, int Parity, class Tensor>
__device__ __forceinline__ float sum_columns264(const Tensor &scores, int row) {
    if constexpr (Step == 32) {
        constexpr int col = 2 * Offset + Parity;
        if constexpr (col < decltype(size<1>(scores))::value) return scores(row, col);
        else return 0.f;
    } else {
        return __fadd_rn(sum_columns264<Step*2,Offset,Parity>(scores,row),
                         sum_columns264<Step*2,Offset+Step,Parity>(scores,row));
    }
}
template<int kNRows> struct QdqSoftmax264 {
    using TensorT=decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max,row_sum;
    template<bool Is_first, bool Check_inf=false, typename Tensor0, typename Tensor1>
    __forceinline__ __device__ void softmax_rescale_o(Tensor0 &acc_s, Tensor1 &acc_o, float alpha) {
        Tensor scores=make_tensor(acc_s.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_s.layout()));
        Tensor output=make_tensor(acc_o.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(decltype(size<0>(scores))::value==kNRows);
        TensorT old=make_fragment_like(row_max);
        if constexpr(Is_first) { cute::fill(old,-INFINITY); cute::fill(row_sum,0.f); }
        else { cute::copy(row_max,old); }
        #pragma unroll
        for(int i=0;i<size(scores);++i) {
            // Mask is applied before this operation; masked -inf must survive
            // a valid but underflowed alpha=0, as in Triton's _scores.
            scores(i)=scores(i)==-INFINITY ? -INFINITY : __fmul_rn(__fmul_rn(scores(i),alpha),float(M_LOG2E));
        }
        FLASH_NAMESPACE::template reduce_max<Is_first>(scores,row_max);
        #pragma unroll
        for(int mi=0;mi<kNRows;++mi) {
            float safe=row_max(mi)==-INFINITY ? 0.f : row_max(mi);
            float factor=exp2_qdq264(__fsub_rn(old(mi),safe));
            row_sum(mi)=__fmul_rn(row_sum(mi),factor);
            #pragma unroll
            for(int ni=0;ni<size<1>(output);++ni) output(mi,ni)=__fmul_rn(output(mi,ni),factor);
            #pragma unroll
            for(int ni=0;ni<size<1>(scores);++ni) scores(mi,ni)=exp2_qdq264(__fadd_rn(__fsub_rn(scores(mi,ni),safe),8.f));
        }
        #if MATCH_SUM264
        // Reproduce the generic forward's 256-column FP32 binary tree.
        // A quad owns a row: each lane holds adjacent columns 2*l,2*l+1,
        // then strides by 8. Reduce column bits 7..3 in registers, bits
        // 2..1 across the quad, and bit 0 last. Zero-pad logical columns.
        #pragma unroll
        for (int mi=0;mi<kNRows;++mi) {
            float even=sum_columns264<1,0,0>(scores,mi);
            float odd=sum_columns264<1,0,1>(scores,mi);
            even=__fadd_rn(even,__shfl_xor_sync(0xffffffff,even,2));
            even=__fadd_rn(even,__shfl_xor_sync(0xffffffff,even,1));
            odd=__fadd_rn(odd,__shfl_xor_sync(0xffffffff,odd,2));
            odd=__fadd_rn(odd,__shfl_xor_sync(0xffffffff,odd,1));
            row_sum(mi)=__fadd_rn(row_sum(mi),__fadd_rn(even,odd));
        }
#else
        FLASH_NAMESPACE::reduce_sum<false>(scores,row_sum);
#endif
    }
    template<bool Is_dropout=false,bool Split=false,typename Tensor0>
    __forceinline__ __device__ TensorT normalize_softmax_lse(Tensor0 &acc_o,float unused,float value_scale=1.f) {
        #if !MATCH_SUM264
        SumOp<float> sum; quad_allreduce_(row_sum,row_sum,sum);
#endif
        TensorT lse=make_fragment_like(row_sum);
        Tensor output=make_tensor(acc_o.data(),FLASH_NAMESPACE::convert_layout_acc_rowcol(acc_o.layout()));
        #pragma unroll
        for(int mi=0;mi<kNRows;++mi) {
            float den=row_sum(mi);float inv=0.f;
            // Match the existing Triton normalization. P quantization,
            // accumulation, sum topology, LSE and STE remain unchanged.
            if(den>0) {
#if MATCH_SUM264
                inv=__fdividef(1.f,den);
#else
                asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(den));
#endif
            }
            lse(mi)=den>0 ? __fsub_rn(__fadd_rn(row_max(mi),__log2f(den)),8.f) : -INFINITY;
            float scale=__fmul_rn(inv,value_scale);
            #pragma unroll
            for(int ni=0;ni<size<1>(output);++ni) output(mi,ni)=__fmul_rn(output(mi,ni),scale);
        }
        return lse;
    }
};
}
