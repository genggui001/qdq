#include "common.cuh"
using namespace qdq_cuda;

// Exact D256 dQ: 128 threads each copy eight 16-byte K/V segments.
// Keep one global base per operand; row/stride and shared swizzles stay
// outside the reverse-64 traversal. Each tile still consumes halves 0,32.
struct DqCopy256 {
    unsigned shared[8];
    const BF* base;
    int64_t stride;
    int row;
    bool aligned;
    __device__ __forceinline__ void init(BF* dst,const BF* src,int first,int heads,int h) {
        row=int(threadIdx.x)>>5;
        int col=(int(threadIdx.x)&31)*8;
        stride=int64_t(heads)*256;
        base=src+int64_t(first+row)*stride+int64_t(h)*256+col;
        aligned=((uintptr_t)src&15u)==0;
        #pragma unroll
        for(int i=0;i<8;++i)
            shared[i]=unsigned(__cvta_generic_to_shared(dst+Mat<32,256>{}(row+4*i,col)));
    }
    __device__ __forceinline__ void issue(int start,int length) const {
        #pragma unroll
        for(int i=0;i<8;++i) {
            const BF* g=base+int64_t(4*i)*stride;
            int bytes=start+row+4*i<length?16:0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(shared[i]),"l"(g),"r"(bytes):"memory");
        }
    }
    __device__ __forceinline__ void advance(int rows) {base+=int64_t(rows)*stride;}
};

// Exact D192: six 16-byte segments per thread have a three-phase
// row/column pattern. Segments i+3 repeat column i, sixteen rows later.
struct DqCopy192 {
    unsigned shared[6];
    const BF* base[3];
    int row[3];
    int64_t stride;
    bool aligned;
    __device__ __forceinline__ void init(BF* dst,const BF* src,int first,int heads,int h) {
        stride=int64_t(heads)*192;
        aligned=((uintptr_t)src&15u)==0;
        #pragma unroll
        for(int j=0;j<3;++j) {
            unsigned index=unsigned(threadIdx.x)*8+j*1024;
            row[j]=index/192;
            int col=index%192;
            base[j]=src+int64_t(first+row[j])*stride+int64_t(h)*192+col;
            shared[j]=unsigned(__cvta_generic_to_shared(dst+Mat<32,192>{}(row[j],col)));
            shared[j+3]=unsigned(__cvta_generic_to_shared(dst+Mat<32,192>{}(row[j]+16,col)));
        }
    }
    __device__ __forceinline__ void issue(int start,int length) const {
        #pragma unroll
        for(int i=0;i<6;++i) {
            const BF* g=base[i%3]+int64_t((i/3)*16)*stride;
            int bytes=start+row[i%3]+(i/3)*16<length?16:0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(shared[i]),"l"(g),"r"(bytes):"memory");
        }
    }
    __device__ __forceinline__ void advance(int rows) {
        #pragma unroll
        for(int j=0;j<3;++j)base[j]+=int64_t(rows)*stride;
    }
};

template<int BD,bool Extras,bool Padded>
__global__ __launch_bounds__(128) void dq_kernel(QdqCudaParams p) {
    constexpr int BM=BD>128?32:64, BN=BD>128?32:64;
    bool head_first=(p.maxq+BM-1)/BM<=65535;
    int qs,ks,qn,kn;int b=blockIdx.z,h=head_first?blockIdx.x:blockIdx.y,kh=h/(p.hq/p.hk);
    if(!lengths(p,b,qs,ks,qn,kn))return;
    int mbase=((p.maxq+BM-1)/BM-1-(head_first?blockIdx.y:blockIdx.x))*BM;
    if(mbase>=qn)return;
    const BF* Q=(const BF*)p.q+(int64_t)qs*p.hq*p.d;
    const BF* O=(const BF*)p.dout+(int64_t)qs*p.hq*p.d;
    const BF* K=(const BF*)p.k+(int64_t)ks*p.hk*p.d;
    const BF* V=(const BF*)p.v+(int64_t)ks*p.hk*p.d;
    extern __shared__ __align__(16) unsigned char storage[];
    BF* sq=(BF*)storage;BF* so=sq+BM*BD;BF* sk=so+BM*BD;BF* sv=sk+BN*BD;BF* ss=sv+BN*BD;
    float2* fields=(float2*)(ss+BM*BN);
    auto sQ=make_tensor(make_smem_ptr(sq),Mat<BM,BD>{});auto sO=make_tensor(make_smem_ptr(so),Mat<BM,BD>{});
    auto sK=make_tensor(make_smem_ptr(sk),Mat<BN,BD>{});auto sV=make_tensor(make_smem_ptr(sv),Mat<BN,BD>{});
    auto sKt=make_tensor(make_smem_ptr(sk),Trans<BN,BD>{});auto sS=make_tensor(make_smem_ptr(ss),Mat<BM,BN>{});
    Mma<2,2> prod;Mma<1,4> cons;
    auto pc=prod.get_slice(threadIdx.x).partition_C(make_identity_tensor(Shape<Int<BM>,Int<BN>>{}));
    auto cc=cons.get_slice(threadIdx.x).partition_C(make_identity_tensor(Shape<Int<BM>,Int<BD>>{}));
    auto pa=make_tiled_copy_A(NormalCopy{},prod);auto pb=make_tiled_copy_B(NormalCopy{},prod);
    auto ca=make_tiled_copy_A(NormalCopy{},cons);auto cb=make_tiled_copy_B(TransCopy{},cons);
    auto dq=make_tensor<float>(shape(cc));clear(dq);
    float alpha=__fmul_rn(__fmul_rn(*p.qs,*p.ks),p.scale),vs=*p.vs;
    constexpr bool RawQK = BD == 256 && !Padded && !Extras;
    const float scale_log2 = RawQK ? qdq_d256::log2_scale(alpha) : 1.f;
    float slope=Extras&&p.slopes?p.slopes[b*p.slope_batch+h]:0.f;
    if(threadIdx.x<BM) {
        int m=mbase+threadIdx.x;float lse=m<qn?p.lse[(int64_t)h*p.tq+qs+m]:CUDART_INF_F;
        fields[threadIdx.x]=make_float2(lse==-CUDART_INF_F?CUDART_INF_F:lse,m<qn?p.delta[(int64_t)(qs+m)*p.hq+h]:0.f);
    }
    stage<BM,BD,128,Padded>(sq,Q,mbase,qn,p.hq,h,p.d);stage<BM,BD,128,Padded>(so,O,mbase,qn,p.hq,h,p.d);wait_copy();
    int end=p.causal?min(kn,max(0,mbase+BM+kn-qn)):kn;
    std::conditional_t<BD==192,DqCopy192,DqCopy256> kcopy,vcopy;
    if constexpr((BD==192 || BD==256) && !Extras && !Padded) {
        if(end>0) {
            int first=((end+63)/64-1)*64;
            kcopy.init(sk,K,first,p.hk,kh);vcopy.init(sv,V,first,p.hk,kh);
        }
    }
    for(int tile=(end+63)/64-1;tile>=0;--tile) {
        // Preserve the original reverse-64 traversal and ascending MMA K order.
        // Reducing physical storage does not reverse the two half tiles.
        #pragma unroll
        for(int sub=0;sub<64;sub+=BN) {
        int nbase=tile*64+sub;
        if constexpr((BD==192 || BD==256) && !Extras && !Padded) {
            if(kcopy.aligned)kcopy.issue(nbase,kn);else stage<BN,BD,128,Padded>(sk,K,nbase,kn,p.hk,kh,p.d);
            if(vcopy.aligned)vcopy.issue(nbase,kn);else stage<BN,BD,128,Padded>(sv,V,nbase,kn,p.hk,kh,p.d);
        } else {
            stage<BN,BD,128,Padded>(sk,K,nbase,kn,p.hk,kh,p.d);stage<BN,BD,128,Padded>(sv,V,nbase,kn,p.hk,kh,p.d);
        }
        wait_copy();
        auto scores=make_tensor<float>(shape(pc));clear(scores);stream_ss(prod,pa,pb,sQ,sK,scores);
        if constexpr(!Extras) {
            // Interior tiles do not need per-element causal/tail predicates.
            if(mbase+BM<=qn&&nbase+BN<=kn&&(!p.causal||nbase+BN-1<=mbase+kn-qn)) {
                #pragma unroll
                for(int i=0;i<size(scores);++i) {
                    float sc=RawQK ? __fmul_rn(scores(i),scale_log2)
                                   : __fmul_rn(__fmul_rn(scores(i),alpha),1.4426950408889634f);
                    scores(i)=ex2(__fsub_rn(sc,fields[int(get<0>(pc(i)))].x));
                }
            } else {
                #pragma unroll
                for(int i=0;i<size(scores);++i) {
                    int r=get<0>(pc(i)),c=get<1>(pc(i));float deriv;
                    float sc=score<false,RawQK>(scores(i),alpha,mbase+r,nbase+c,qn,kn,0.f,p,deriv);
                    if constexpr (RawQK) sc=__fmul_rn(sc,scale_log2);
                    scores(i)=ex2(__fsub_rn(sc,fields[r].x));
                }
            }
        }
        auto dp=make_tensor<float>(shape(pc));clear(dp);stream_ss(prod,pa,pb,sO,sV,dp);
        auto ds=make_tensor<BF>(shape(pc));
        #pragma unroll
        for(int i=0;i<size(scores);++i) {
            int r=get<0>(pc(i)),c=get<1>(pc(i)),m=mbase+r,n=nbase+c;
            float delta=fields[r].y;
            if constexpr(Extras) {
                float deriv,sc=score<true>(scores(i),alpha,m,n,qn,kn,slope,p,deriv);
                float diff;
                if(p.dropout>0) {
                    float grad=__fmul_rn(dp(i),vs);
                    grad=keep(p,h,qs+m,n)?__fdividef(grad,1.f-p.dropout):0.f;
                    diff=__fsub_rn(grad,delta);
                } else diff=__fmaf_rn(dp(i),vs,-delta);
                ds(i)=BF(__fmul_rn(__fmul_rn(ex2(__fsub_rn(sc,fields[r].x)),diff),deriv));
            } else ds(i)=BF(__fmul_rn(scores(i),__fmaf_rn(dp(i),vs,-delta)));
        }
        store_pairs<Mat<BM,BN>>(ss,ds,pc);
        __syncthreads();stream_ss(cons,ca,cb,sS,sKt,dq);__syncthreads();
        if constexpr((BD==192 || BD==256) && !Extras && !Padded) {
            // 0 -> 32, then 32 -> -64: retain ascending halves within
            // each descending 64-key tile, including the final partial tile.
            kcopy.advance(sub==0?32:-96);vcopy.advance(sub==0?32:-96);
        }
        }
    }
    float scale=__fmul_rn(p.scale,*p.ks);
    #pragma unroll
    for(int i=0;i<size(dq);++i) {
        int m=mbase+get<0>(cc(i)),d=get<1>(cc(i));
        if(m<qn&&d<p.d)((BF*)p.dq)[((int64_t)(qs+m)*p.hq+h)*p.d+d]=BF(__fmul_rn(dq(i),scale));
    }
}
template<int BD,bool Extras,bool Padded>
cudaError_t launch_dq(const QdqCudaParams& p,cudaStream_t stream) {
    constexpr int BM=BD>128?32:64, BN=BD>128?32:64;
    constexpr int smem=2*(2*BM*BD+2*BN*BD+BM*BN)+BM*8;
    auto fn=dq_kernel<BD,Extras,Padded>;
    auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);if(err!=cudaSuccess)return err;
    int tiles=(p.maxq+BM-1)/BM;dim3 grid=tiles<=65535?dim3(p.hq,tiles,p.batch):dim3(tiles,p.hq,p.batch);
    fn<<<grid,128,smem,stream>>>(p);return cudaGetLastError();
}
cudaError_t qdq_dq(const QdqCudaParams& p,cudaStream_t s) {
    if(!p.tq||!p.maxq)return cudaSuccess;
    if(p.d<=64)return p.d==64 ? (extras(p)?launch_dq<64,true,false>(p,s):launch_dq<64,false,false>(p,s)) : (extras(p)?launch_dq<64,true,true>(p,s):launch_dq<64,false,true>(p,s));
    if(p.d<=128)return p.d==128 ? (extras(p)?launch_dq<128,true,false>(p,s):launch_dq<128,false,false>(p,s)) : (extras(p)?launch_dq<128,true,true>(p,s):launch_dq<128,false,true>(p,s));
    // Exact D192 is a finite AOT variant; sequence lengths stay runtime.
    if(p.d==192)return extras(p)?launch_dq<192,true,false>(p,s):launch_dq<192,false,false>(p,s);
    return p.d==256 ? (extras(p)?launch_dq<256,true,false>(p,s):launch_dq<256,false,false>(p,s)) : (extras(p)?launch_dq<256,true,true>(p,s):launch_dq<256,false,true>(p,s));
}
