#include <cute/tensor.hpp>
#include <cutlass/bfloat16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
using namespace cute;
using BF=cutlass::bfloat16_t;
using Atom=MMA_Atom<SM80_16x8x16_F32BF16BF16F32_TN>;
template<int M,int N> using Mma=TiledMMA<Atom,Layout<Shape<Int<M>,Int<N>,_1>>,Tile<Int<16*M>,Int<16*N>,_16>>;
using RowAtom=decltype(composition(Swizzle<3,3,3>{},Layout<Shape<_8,_64>,Stride<_64,_1>>{}));
template<int Rows> using RowMatrix=decltype(tile_to_shape(RowAtom{},Shape<Int<Rows>,_128>{}));
using Matrix=RowMatrix<64>;
using Transposed=decltype(composition(Matrix{},Layout<Shape<_128,_64>,Stride<_64,_1>>{}));
template<int Rows> using Prob=decltype(tile_to_shape(RowAtom{},Shape<Int<Rows>,_64>{}));
using NormalCopy=Copy_Atom<SM75_U32x4_LDSM_N,BF>;
using TransCopy=Copy_Atom<SM75_U16x8_LDSM_T,BF>;

__device__ __forceinline__ float ex2(float x){float y;asm("ex2.approx.ftz.f32 %0,%1;":"=f"(y):"f"(x));return y;}
__device__ __forceinline__ float quant_p(float x){
 unsigned b=__float_as_uint(x);float normal=__uint_as_float((b+0x7ffffu+((b>>20)&1u))&0xfff00000u);
 float sub=__fsub_rn(__fadd_rn(x,16384.f),16384.f);return x<0.015625f?sub:normal;
}
template<int Rows,class Layout>
__device__ __forceinline__ void stage(BF* dst,BF const* src,int row0,int length,int heads,int h,Layout layout){
 #pragma unroll
 for(int part=0;part<Rows/8;++part){
  int i=threadIdx.x*8+part*(128*8);
  unsigned ui=static_cast<unsigned>(i);int row=int(ui/128u),col=int(ui%128u);unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(dst+layout(static_cast<unsigned>(row),static_cast<unsigned>(col))));
  BF const* p=src+((long long)(row0+row)*heads+h)*128+col;int bytes=row0+row<length?16:0;
  asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(sm),"l"(p),"r"(bytes):"memory");
 }
}
// Proven by layout156.cpp: Matrix(tid*8 + Part*1024) = base + Part*512 BF16.
template<int Part>
__device__ __forceinline__ void stage_query_part(unsigned sm,BF const* src,int row0,int length,int heads,int h){
 unsigned ui=threadIdx.x*8+Part*(128*8);int row=int(ui/128u),col=int(ui%128u);
 BF const* p=src+((long long)(row0+row)*heads+h)*128+col;int bytes=row0+row<length?16:0;
 asm volatile("cp.async.cg.shared.global [%0 + %3],[%1],16,%2;"::"r"(sm),"l"(p),"r"(bytes),"n"(Part*1024):"memory");
}
__device__ __forceinline__ void stage_query(BF* dst,BF const* src,int row0,int length,int heads,int h,Matrix layout){
 unsigned ui=threadIdx.x*8;
 unsigned sm=static_cast<unsigned>(__cvta_generic_to_shared(dst+layout(ui/128u,ui%128u)));
 stage_query_part<0>(sm,src,row0,length,heads,h);
 stage_query_part<1>(sm,src,row0,length,heads,h);
 stage_query_part<2>(sm,src,row0,length,heads,h);
 stage_query_part<3>(sm,src,row0,length,heads,h);
 stage_query_part<4>(sm,src,row0,length,heads,h);
 stage_query_part<5>(sm,src,row0,length,heads,h);
 stage_query_part<6>(sm,src,row0,length,heads,h);
 stage_query_part<7>(sm,src,row0,length,heads,h);
}
__device__ __forceinline__ void wait_copy(){asm volatile("cp.async.commit_group; cp.async.wait_group 0;":::"memory");__syncthreads();}

// Explicitly allocate only one K16 fragment of each shared operand.
template<class MM,class CA,class CB,class SA,class SB,class ACC>
__device__ __forceinline__ void stream_ss(MM mma,CA copy_a,CB copy_b,SA sa,SB sb,ACC& acc){
 auto thr=mma.get_slice(threadIdx.x);
 auto shape_a=shape(thr.partition_fragment_A(sa));auto shape_b=shape(thr.partition_fragment_B(sb));
 auto a=make_tensor<BF>(make_shape(get<0>(shape_a),get<1>(shape_a),_1{}));
 auto b=make_tensor<BF>(make_shape(get<0>(shape_b),get<1>(shape_b),_1{}));
 auto ta=copy_a.get_slice(threadIdx.x);auto tb=copy_b.get_slice(threadIdx.x);
 auto from_a=ta.partition_S(sa);auto from_b=tb.partition_S(sb);
 auto to_a=ta.retile_D(a);auto to_b=tb.retile_D(b);
 #pragma unroll
 for(int ki=0;ki<size<2>(from_a);++ki){
  cute::copy(copy_a,from_a(_,_,ki),to_a(_,_,_0{}));
  cute::copy(copy_b,from_b(_,_,ki),to_b(_,_,_0{}));
  cute::gemm(mma,a(_,_,_0{}),b(_,_,_0{}),acc);
 }
}

// dV only: finish all shared dO reads before reusing so for the next query.
template<class MM,class CA,class CB,class SA,class SB,class ACC>
__device__ __forceinline__ void stream_dv_prefetch(MM mma,CA copy_a,CB copy_b,SA sa,SB sb,ACC& acc,
 BF* so,BF const* DO,int next,int qn,int hq,int h){
 auto thr=mma.get_slice(threadIdx.x);
 auto shape_a=shape(thr.partition_fragment_A(sa));
 auto a=make_tensor<BF>(make_shape(get<0>(shape_a),get<1>(shape_a),_1{}));
 auto b=make_tensor<BF>(shape(thr.partition_fragment_B(sb)));
 auto ta=copy_a.get_slice(threadIdx.x);auto tb=copy_b.get_slice(threadIdx.x);
 auto from_a=ta.partition_S(sa);auto from_b=tb.partition_S(sb);
 auto to_a=ta.retile_D(a);auto to_b=tb.retile_D(b);
 #pragma unroll
 for(int ki=0;ki<size<2>(from_b);++ki){
  cute::copy(copy_b,from_b(_,_,ki),to_b(_,_,ki));
 }
 __syncthreads(); // Existing Pq-store barrier also releases the shared dO buffer.
 if(next<qn)stage_query(so,DO,next,qn,hq,h,Matrix{});
 #pragma unroll
 for(int ki=0;ki<size<2>(from_a);++ki){
  cute::copy(copy_a,from_a(_,_,ki),to_a(_,_,_0{}));
  cute::gemm(mma,a(_,_,_0{}),b(_,_,ki),acc);
 }
}

template<bool Pair,int Rows,class R,class C>
__device__ __forceinline__ void store_p(BF* dst,R const& r,C const& coords){
 if constexpr(Pair){
  #pragma unroll
  for(int i=0;i<size(r);i+=2){
   unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(dst+Prob<Rows>{}(unsigned(get<0>(coords(i))),unsigned(get<1>(coords(i))))));
   unsigned value=unsigned(r(i).raw())|(unsigned(r(i+1).raw())<<16);
   asm volatile("st.shared.b32 [%0],%1;"::"r"(address),"r"(value):"memory");
  }
 }else{
  #pragma unroll
  for(int i=0;i<size(r);++i){
   unsigned address=static_cast<unsigned>(__cvta_generic_to_shared(dst+Prob<Rows>{}(unsigned(get<0>(coords(i))),unsigned(get<1>(coords(i))))));
   unsigned short value=r(i).raw();
   asm volatile("st.shared.b16 [%0],%1;"::"r"(address),"h"(value):"memory");
  }
 }
}

// One launch, uniform full/tail CTA branch; all 128 threads copy and synchronize.
template<int Rows,bool HeadFirst,bool Pair>
__device__ __forceinline__ void body(BF const* Q,BF const* K,BF const* V,BF const* DO,
 float const* QS,float const* KS,float const* VS,float const* META,float const* HIST,
 float* DK,float* DV,int qn,int kn,int hq,int hk,int TQ,float scale){
 extern __shared__ __align__(16) unsigned char storage[];
 BF* sk=reinterpret_cast<BF*>(storage);BF* sv=sk+Rows*128;BF* sq=sv+Rows*128;BF* so=sq+8192;BF* sp=so+8192;
 float4* rowmeta=reinterpret_cast<float4*>(storage+2*(2*Rows*128+2*8192+Rows*64));
 int idx=HeadFirst?blockIdx.y:blockIdx.x;
 int h=HeadFirst?blockIdx.x:blockIdx.y,kh=h/(hq/hk),tile=idx/4,sub=idx%4,nbase=tile*224+sub*64;
 auto sK=make_tensor(make_smem_ptr(sk),RowMatrix<Rows>{});auto sV=make_tensor(make_smem_ptr(sv),RowMatrix<Rows>{});
 auto sQ=make_tensor(make_smem_ptr(sq),Matrix{});auto sO=make_tensor(make_smem_ptr(so),Matrix{});
 auto sQt=make_tensor(make_smem_ptr(sq),Transposed{});auto sOt=make_tensor(make_smem_ptr(so),Transposed{});
 auto sP=make_tensor(make_smem_ptr(sp),Prob<Rows>{});
 using Producer=Mma<2,2>;
 using Consumer=Mma<1,4>;
 Producer prod;Consumer cons;auto pt=prod.get_slice(threadIdx.x);auto ct=cons.get_slice(threadIdx.x);
 auto pc=pt.partition_C(make_identity_tensor(Shape<Int<Rows>,_64>{}));
 auto cc=ct.partition_C(make_identity_tensor(Shape<Int<Rows>,_128>{}));
 auto dk=make_tensor<float>(shape(cc));auto dv=make_tensor<float>(shape(cc));clear(dk);clear(dv);
 auto pca=make_tiled_copy_A(NormalCopy{},prod);auto pcb=make_tiled_copy_B(NormalCopy{},prod);
 auto cca=make_tiled_copy_A(NormalCopy{},cons);auto ccb=make_tiled_copy_B(TransCopy{},cons);
 float alpha=__fmul_rn(__fmul_rn(*QS,*KS),scale);float vs=*VS;
 stage<Rows>(sk,K,nbase,kn,hk,kh,RowMatrix<Rows>{});stage<Rows>(sv,V,nbase,kn,hk,kh,RowMatrix<Rows>{});wait_copy();
 int first=max(0,nbase+qn-kn)/64*64;
 if(first<qn){stage_query(sq,Q,first,qn,hq,h,Matrix{});stage_query(so,DO,first,qn,hq,h,Matrix{});}
 for(int start=first;start<qn;start+=64){
  if(threadIdx.x<64){
   int m=start+threadIdx.x;float lse=CUDART_INF_F,delta=0.f,maximum=-CUDART_INF_F;
   if(m<qn){float2 pair=reinterpret_cast<float2 const*>(META)[(long long)h*TQ+m];lse=pair.x;delta=pair.y;}
   lse=lse==-CUDART_INF_F?CUDART_INF_F:lse;
   if(m<qn&&tile*224<kn&&tile*224<=m+kn-qn)maximum=HIST[((long long)tile*hq+h)*TQ+m];
   float safe=maximum==-CUDART_INF_F?0.f:maximum;
   // Preserve the -Inf history sentinel so masked P has a zero factor.
   float factor=ex2(__fsub_rn(__fsub_rn(maximum,lse),8.f));
   rowmeta[threadIdx.x]=make_float4(lse,delta,safe,factor);
  }
  wait_copy();
  auto scores=make_tensor<float>(shape(pc));clear(scores);
  stream_ss(prod,pca,pcb,sK,sQ,scores);
  #pragma unroll
  for(int i=0;i<size(scores);++i){
   int n=nbase+get<0>(pc(i)),m=start+get<1>(pc(i));
   float raw=__fmul_rn(scores(i),alpha);
   scores(i)=(m<qn&&n<kn&&n<=m+kn-qn)?__fmul_rn(raw,1.4426950408889634f):-CUDART_INF_F;
  }
  auto dp=make_tensor<float>(shape(pc));clear(dp);stream_ss(prod,pca,pcb,sV,sO,dp);
  auto ds=make_tensor<BF>(shape(scores));
  #pragma unroll
  for(int i=0;i<size(scores);++i){
   float4 fields=rowmeta[int(get<1>(pc(i)))];float lse=fields.x,delta=fields.y;
   float p=ex2(__fsub_rn(scores(i),lse));float d=__fmaf_rn(dp(i),vs,-delta);ds(i)=BF(__fmul_rn(p,d));
  }
  store_p<Pair,Rows>(sp,ds,pc);__syncthreads();stream_ss(cons,cca,ccb,sP,sQt,dk);__syncthreads();
  if(start+64<qn)stage_query(sq,Q,start+64,qn,hq,h,Matrix{});
  auto pq=make_tensor<BF>(shape(scores));
  #pragma unroll
  for(int i=0;i<size(scores);++i){
   float4 fields=rowmeta[int(get<1>(pc(i)))];float safe=fields.z,factor=fields.w;
   float u=ex2(__fadd_rn(__fsub_rn(scores(i),safe),8.f));
   pq(i)=BF(__fmul_rn(quant_p(u),factor));
  }
  store_p<Pair,Rows>(sp,pq,pc);stream_dv_prefetch(cons,cca,ccb,sP,sOt,dv,so,DO,start+64,qn,hq,h);
  __syncthreads();
 }
 float kscale=__fmul_rn(scale,*QS);
 #pragma unroll
 for(int i=0;i<size(dk);++i){int n=nbase+get<0>(cc(i)),d=get<1>(cc(i));if(n<kn){long long off=((long long)n*hq+h)*128+d;DK[off]=__fmul_rn(dk(i),kscale);DV[off]=dv(i);}}
}
// Sequence setup is uniform across the CTA and precedes every async copy.
#define ARGS BF const* q,BF const* k,BF const* v,BF const* dout,float const* qs,float const* ks,float const* vs,float const* meta,float const* hist,float* dk,float* dv,int const* cq,int const* ck,int tq,int tk,int maxq,int maxk,int hq,int hk,float scale
#define FORWARD_ARGS q,k,v,dout,qs,ks,vs,meta,hist,dk,dv,cq,ck,tq,tk,maxq,maxk,hq,hk,scale

template<bool HeadFirst>
__device__ __forceinline__ void dispatch(ARGS) {
 int b=blockIdx.z;
 int qstart=cq?cq[b]:b*maxq, qend=cq?cq[b+1]:(b+1)*maxq;
 int kstart=ck?ck[b]:b*maxk, kend=ck?ck[b+1]:(b+1)*maxk;
 // Public async validation rejects invalid prefixes; keep native memory accesses bounded too.
 if(qstart<0||qend<qstart||qend>tq||kstart<0||kend<kstart||kend>tk)return;
 int qn=qend-qstart,kn=kend-kstart;
 int idx=HeadFirst?blockIdx.y:blockIdx.x;
 if(qn>maxq||kn>maxk||idx/4*224+idx%4*64>=kn)return;
 q+=(long long)qstart*hq*128;dout+=(long long)qstart*hq*128;
 k+=(long long)kstart*hk*128;v+=(long long)kstart*hk*128;
 meta+=(long long)qstart*2;hist+=qstart;
 dk+=(long long)kstart*hq*128;dv+=(long long)kstart*hq*128;
 if(idx%4==3)body<32,HeadFirst,true>(q,k,v,dout,qs,ks,vs,meta,hist,dk,dv,qn,kn,hq,hk,tq,scale);
 else body<64,HeadFirst,true>(q,k,v,dout,qs,ks,vs,meta,hist,dk,dv,qn,kn,hq,hk,tq,scale);
}
extern "C" __global__ __launch_bounds__(128) void fp8_qdq_dkv_batch_h0(ARGS){dispatch<false>(FORWARD_ARGS);}
extern "C" __global__ __launch_bounds__(128) void fp8_qdq_dkv_batch_h1(ARGS){dispatch<true>(FORWARD_ARGS);}

#include "qdq_dkv_batch.h"
cudaError_t qdq_dkv_batch_initialize() {
 cudaError_t status=cudaFuncSetAttribute(fp8_qdq_dkv_batch_h0,cudaFuncAttributeMaxDynamicSharedMemorySize,74752);
 if(status!=cudaSuccess)return status;
 return cudaFuncSetAttribute(fp8_qdq_dkv_batch_h1,cudaFuncAttributeMaxDynamicSharedMemorySize,74752);
}
cudaError_t qdq_dkv_batch_resources(bool head_first,QdqDkvBatchResources* out) {
 auto fn=head_first?fp8_qdq_dkv_batch_h1:fp8_qdq_dkv_batch_h0;cudaFuncAttributes attr;
 cudaError_t status=cudaFuncGetAttributes(&attr,fn);if(status!=cudaSuccess)return status;
 out->registers=attr.numRegs;out->local_bytes=int(attr.localSizeBytes);
 out->static_shared=int(attr.sharedSizeBytes);out->max_dynamic_shared=attr.maxDynamicSharedSizeBytes;
 return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&out->active_blocks,fn,128,74752);
}
cudaError_t qdq_dkv_batch_launch(const void* q,const void* k,const void* v,const void* dout,
 const float* qs,const float* ks,const float* vs,const float* metadata,const float* history,
 float* dk,float* dv,const int* cq,const int* ck,int tq,int tk,int maxq,int maxk,int batch,int hq,int hk,float scale,bool head_first,cudaStream_t stream) {
 const int tiles=(maxk+223)/224*4;
 const dim3 grid=head_first?dim3(hq,tiles,batch):dim3(tiles,hq,batch);
 auto fn=head_first?fp8_qdq_dkv_batch_h1:fp8_qdq_dkv_batch_h0;
 fn<<<grid,128,74752,stream>>>(static_cast<const BF*>(q),static_cast<const BF*>(k),static_cast<const BF*>(v),static_cast<const BF*>(dout),qs,ks,vs,metadata,history,dk,dv,cq,ck,tq,tk,maxq,maxk,hq,hk,scale);
 return cudaGetLastError();
}
