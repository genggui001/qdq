#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include "flash.h"
#include "multidim_preprocess.h"

__device__ __forceinline__ float ex259(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float quant259(float x){
 unsigned b=__float_as_uint(x);
#if BIAS265
 unsigned biased=(b&0x7f800000u)+0x0a000000u;
 float magic=__uint_as_float(biased<0x46800000u?0x46800000u:biased);
 return __fsub_rn(__fadd_rn(x,magic),magic);
#else
 float normal=__uint_as_float((b+0x7ffffu+((b>>20)&1u))&0xfff00000u);
 return x<0.015625f?__fsub_rn(__fadd_rn(x,16384.f),16384.f):normal;
#endif
}
#include "multidim_kernel_v2.h"

#ifndef NW265
#define NW265 8
#endif
constexpr int D=HD262, BM=BM262, BN=BN262, THREADS=NW265*32;
constexpr int DeltaBD=D<=32?32:D<=64?64:D<=128?128:256;
constexpr int Lanes=DeltaBD/8;
using NativeTraits265 = Flash_bwd_kernel_traits<D,BM,BN,NW265,MS262,NKV262,MQ262,VREG262,NODB262,cutlass::bfloat16_t>;
#if NW265 == 4
// FA2's original eight-warp dQ accumulation copy covers 256 threads.
// Preserve its value ordering while covering the entire tile with 128.
struct Traits259 : NativeTraits265 {
 using GmemLayoutAtomdQaccum = std::conditional_t<NativeTraits265::kBlockKSmem==32,
    cute::Layout<cute::Shape<cute::_16,cute::_8>,cute::Stride<cute::_8,cute::_1>>,
    cute::Layout<cute::Shape<cute::_8,cute::_16>,cute::Stride<cute::_16,cute::_1>>>;
 using GmemTiledCopydQaccum = decltype(cute::make_tiled_copy(
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>,float>{},
    GmemLayoutAtomdQaccum{},cute::Layout<cute::Shape<cute::_1,cute::_4>>{}));
 using GmemTiledCopydQaccumAtomicAdd = decltype(cute::make_tiled_copy(
    cute::Copy_Atom<cute::AutoVectorizingCopyWithAssumedAlignment<128>,float>{},
    cute::Layout<cute::Shape<cute::_4,cute::_32>,cute::Stride<cute::_32,cute::_1>>{},
    cute::Layout<cute::Shape<cute::_1,cute::_1>>{}));
};
#else
using Traits259=NativeTraits265;
#endif

struct Params259 : FLASH_NAMESPACE::Flash_bwd_params {
 const float *qs,*ks,*vs,*out32,*history;
 float dk_scale,value_scale;
 float *kref,*parts,*row_residual;
 bool residual;
};
// Projection is computed once per sequence/KV head from quantized K codes.
// The guard is independent of gradients and the reference oracle.
__global__ void fa265_projection_parts(Params259 p,int chunks) {
 int b=blockIdx.z,h=blockIdx.y,tile=blockIdx.x,d=threadIdx.x;
 if(d>=D)return;
 int ks=p.cu_seqlens_k[b],kn=p.cu_seqlens_k[b+1]-ks;
 float lo=INFINITY,hi=-INFINITY;
 const auto* k=(const cutlass::bfloat16_t*)p.k_ptr;
 for(int n=tile*128;n<min(kn,(tile+1)*128);++n) {
  float x=float(k[int64_t(ks+n)*p.k_row_stride+h*D+d]);
  lo=fminf(lo,x);hi=fmaxf(hi,x);
 }
 int64_t off=((int64_t(b)*p.h_k+h)*chunks+tile)*(2*D)+d;
 p.parts[off]=lo;p.parts[off+D]=hi;
}
__global__ void fa265_projection_finish(Params259 p,int chunks) {
 int b=blockIdx.y,h=blockIdx.x,d=threadIdx.x;
 int kn=p.cu_seqlens_k[b+1]-p.cu_seqlens_k[b];
 float lo=INFINITY,hi=-INFINITY;
 for(int tile=0;d<D && tile<chunks;++tile) {
  int64_t off=((int64_t(b)*p.h_k+h)*chunks+tile)*(2*D)+d;
  lo=fminf(lo,p.parts[off]);hi=fmaxf(hi,p.parts[off+D]);
 }
 // Only compensate a common component that dominates channel variation.
 // For same-sign [a,b] with max(|a|,|b|)<=2*min(|a|,|b|),
 // max |K-midpoint| <= |midpoint|/3. Wide/long-tail channels stay unchanged.
 float low_abs=fminf(fabsf(lo),fabsf(hi));
 float high_abs=fmaxf(fabsf(lo),fabsf(hi));
 bool eligible=d<D && kn>0 && (lo>0.f || hi<0.f) && high_abs<=2.f*low_abs;
 int enabled=__syncthreads_or(eligible);
 int64_t off=(int64_t(b)*p.h_k+h)*(D+1);
 if(d<D)p.kref[off+d]=eligible?__fmul_rn(__fadd_rn(lo,hi),0.5f):0.f;
 if(d==0)p.kref[off+D]=float(enabled);
}

template<bool Causal>
__global__ void fa265_residual_main(Params259 p) {

    p.dk_scale=__fmul_rn(p.scale_softmax,*p.qs);
    // FP32 stage5 buffers are zero-initialized. Do not enter native BF16
    // zero-store epilogue for an empty query sequence.
    if constexpr (FA259_STAGE==5) {
        if(p.cu_seqlens_q[blockIdx.y]==p.cu_seqlens_q[blockIdx.y+1])return;
    }
    p.value_scale=*p.vs;
    p.scale_softmax=__fmul_rn(__fmul_rn(*p.qs,*p.ks),p.scale_softmax);
    FLASH_NAMESPACE::compute_dq_dk_dv_seqk_parallel<Traits259,false,Causal,false,false,false,true,false>(p);
}
__global__ void fa265_residual_prepare(const Params259 p) {

    if constexpr(FA259_STAGE==1) FLASH_NAMESPACE::compute_dot_do_o<true,Traits259>(p);
    else {
        const int b=blockIdx.y,h=blockIdx.z,qs=p.cu_seqlens_q[b],qn=p.cu_seqlens_q[b+1]-qs;
        int start=blockIdx.x*BM;
        if(start>=qn)return;
        const int lane=threadIdx.x%Lanes;
        for(int r=threadIdx.x/Lanes;r<BM;r+=THREADS/Lanes) {
            int m=start+r;float value=0.f;
            #pragma unroll
            for(int j=0;j<8;++j) {
                int index=j<2?1-j:j,d=lane*8+index;
                int64_t off=(int64_t(qs+m)*p.h+h)*D+d;
                float a=m<qn && d<D?p.out32[off]:0.f;
                float bb=m<qn && d<D?float(((cutlass::bfloat16_t*)p.do_ptr)[off]):0.f;
                value=j==0?__fmul_rn(a,bb):__fmaf_rn(a,bb,value);
            }
            #pragma unroll
            for(int stride=Lanes/2;stride>0;stride/=2)value=__fadd_rn(value,__shfl_xor_sync(0xffffffff,value,stride,Lanes));
            // Native FA2 consumes the complete final tile, including padded
            // rows. Their delta must be zero (zero times NaN is not zero).
            if(lane==0)((float*)p.dsoftmax_sum)[int64_t(h)*(p.total_q+128*p.b)+qs+128*b+m]=value;
            if(p.residual && lane==0 && m<qn)p.row_residual[int64_t(qs+m)*p.h+h]=0.f;
        }
        // Same padded per-query dQ accumulation region as native FA2.
        for(int i=threadIdx.x*4;i<BM*D;i+=THREADS*4) {
            int r=i/D,d=i%D;
            int64_t off=(int64_t(qs+128*b+start+r)*p.h+h)*D+d;
            ((float4*)((float*)p.dq_accum_ptr+off))[0]=make_float4(0,0,0,0);
        }
    }
}
__global__ void fa265_residual_finish(Params259 p) {
    p.scale_softmax_rp_dropout=__fmul_rn(p.scale_softmax,*p.ks);
    FLASH_NAMESPACE::convert_dQ<Traits259>(p,1);
}

void run(std::vector<torch::Tensor> t,int batch,int maxq,int maxk,double scale,bool causal,int op,bool residual) {
    TORCH_CHECK(t.size()==22,"Expected 22 tensors");
    auto q=t[0],k=t[1];c10::cuda::CUDAGuard guard(q.device());
    TORCH_CHECK(q.is_cuda()&&q.scalar_type()==at::kBFloat16&&q.dim()==3&&q.size(2)==D,"Wrong head dimension");
    TORCH_CHECK(t[11].scalar_type()==at::kInt&&t[12].scalar_type()==at::kInt,"varlen prefixes");
    int tq=q.size(0),hq=q.size(1),hk=k.size(1);Params259 p{};p.residual=residual;
    p.q_ptr=q.data_ptr();p.k_ptr=k.data_ptr();p.v_ptr=t[2].data_ptr();
    p.o_ptr=t[3].data_ptr();p.do_ptr=t[4].data_ptr();p.softmax_lse_ptr=t[5].data_ptr();
    p.dq_ptr=t[6].data_ptr();p.dk_ptr=t[7].data_ptr();p.dv_ptr=t[8].data_ptr();
    p.dq_accum_ptr=t[9].data_ptr();p.dsoftmax_sum=t[10].data_ptr();
    p.cu_seqlens_q=t[11].data_ptr<int>();p.cu_seqlens_k=t[12].data_ptr<int>();
    p.rng_state=reinterpret_cast<uint64_t*>(t[13].data_ptr());
    p.out32=t[14].data_ptr<float>();p.history=t[15].data_ptr<float>();
    p.qs=t[16].data_ptr<float>();p.ks=t[17].data_ptr<float>();p.vs=t[18].data_ptr<float>();
    p.kref=t[19].data_ptr<float>();p.parts=t[20].data_ptr<float>();p.row_residual=t[21].data_ptr<float>();
    p.h=hq;p.h_k=hk;p.h_h_k_ratio=hq/hk;p.d=p.d_rounded=D;
    p.b=batch;p.seqlen_q=maxq;p.seqlen_k=maxk;p.total_q=tq;
    p.seqlen_q_rounded=(maxq+127)/128*128;p.seqlen_k_rounded=(maxk+127)/128*128;
    p.q_row_stride=p.o_row_stride=p.do_row_stride=p.dq_row_stride=p.dk_row_stride=p.dv_row_stride=hq*D;
    p.k_row_stride=p.v_row_stride=hk*D;
    p.q_head_stride=p.o_head_stride=p.do_head_stride=p.dq_head_stride=p.dk_head_stride=p.dv_head_stride=D;
    p.k_head_stride=p.v_head_stride=D;
    p.q_batch_stride=p.o_batch_stride=p.do_batch_stride=p.dq_batch_stride=maxq*hq*int64_t(D);
    p.k_batch_stride=p.v_batch_stride=maxk*hk*int64_t(D);
    p.dk_batch_stride=p.dv_batch_stride=maxk*hq*int64_t(D);
    p.deterministic=false;p.is_seqlens_k_cumulative=true;p.unpadded_lse=true;
    p.scale_softmax=scale;p.scale_softmax_log2=scale*float(M_LOG2E);p.scale_softmax_rp_dropout=scale;
    p.p_dropout=p.rp_dropout=1.f;p.is_bf16=true;p.is_causal=causal;
    p.window_size_left=-1;p.window_size_right=causal?0:-1;
    auto s=at::cuda::getCurrentCUDAStream();dim3 gm((maxq+BM-1)/BM,batch,hq),gn((maxk+BN-1)/BN,batch,hq);
    int chunks=(std::min(maxk,int(k.size(0)))+127)/128;
    if(residual && (op==0||op==4)) {
        if(chunks)fa265_projection_parts<<<dim3(chunks,hk,batch),256,0,s>>>(p,chunks);
        fa265_projection_finish<<<dim3(hk,batch),256,0,s>>>(p,chunks);
    }
    if(maxq>0 && (op==0||op==1))fa265_residual_prepare<<<gm,THREADS,0,s>>>(p);
    if(maxq>0 && maxk>0 && (op==0||op==2)){
        auto fn=causal?fa265_residual_main<true>:fa265_residual_main<false>;
        C10_CUDA_CHECK(cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,Traits259::kSmemSize1colblock));
        fn<<<gn,THREADS,Traits259::kSmemSize1colblock,s>>>(p);
    }
    if(maxq>0 && (op==0||op==3))fa265_residual_finish<<<gm,THREADS,Traits259::kSmemdQSize,s>>>(p);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<std::array<int,5>> layout262() {
 using namespace cute;
 typename Traits259::TiledMmaSdP mma;
 std::vector<std::array<int,5>> result;
 for(int tid=0;tid<THREADS;++tid) {
  auto thread=mma.get_thread_slice(tid);
  auto coords=thread.partition_C(make_identity_tensor(Shape<Int<BM>,Int<BN>>{}));
  auto split=logical_divide(coords.layout(),Shape<_2>{});
  auto rowcol=make_layout(make_layout(get<0,1>(split),get<1>(split)),make_layout(get<0,0>(split),get<2>(split)));
  auto rows=make_tensor(coords.data(),rowcol);
  for(int m=0;m<size<0>(rows);++m)for(int n=0;n<size<1>(rows);++n)
   result.push_back({tid,m,n,int(get<0>(rows(m,n))),int((tid/32/MS262)*(BN/(16*NW265/MS262))*16+(tid%4)*2+(n/2)*8+(n%2))});
 }
 return result;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);m.def("layout",&layout262);m.def("config",[]{return std::vector<int>{D,BM,BN,NW265,MS262,NKV262,MQ262,VREG262,NODB262,Traits259::kSmemSize1colblock,LN262};});}
