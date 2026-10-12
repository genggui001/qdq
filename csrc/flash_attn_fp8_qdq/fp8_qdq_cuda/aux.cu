#include "common.cuh"
using namespace qdq_cuda;

__global__ void quantize_kernel(QdqCudaParams p,const BF* q,const BF* k,const BF* v,bool* valid) {
    int64_t nq=(int64_t)p.tq*p.hq*p.d,nk=(int64_t)p.tk*p.hk*p.d;
    int64_t qb=(nq+1023)/1024,kb=(nk+1023)/1024;
    int which=blockIdx.x<qb?0:(blockIdx.x<qb+kb?1:2);
    int64_t i=((int64_t)blockIdx.x-(which==0?0:which==1?qb:qb+kb))*1024+threadIdx.x*8;
    if(blockIdx.x==0) {
        bool ok=true;
        if(threadIdx.x==0) {
            ok=*p.qs>0&&isfinite(*p.qs)&&*p.ks>0&&isfinite(*p.ks)&&*p.vs>0&&isfinite(*p.vs);
            if(p.cq)ok=ok&&p.cq[0]==0&&p.ck[0]==0&&p.cq[p.batch]==p.tq&&p.ck[p.batch]==p.tk;
        }
        if(p.cq)for(int b=threadIdx.x;b<p.batch;b+=blockDim.x) {
            int qs,ks,qn,kn;ok=lengths(p,b,qs,ks,qn,kn)&&ok;
        }
        int bad=__syncthreads_or(!ok);
        if(threadIdx.x==0)*valid=!bad;
    }
    int64_t count=which==0?nq:nk;
    const BF* src=which==0?q:which==1?k:v;
    BF* dst=(BF*)(which==0?p.q:which==1?p.k:p.v);
    float scale=*(which==0?p.qs:which==1?p.ks:p.vs);
    if(i+7<count&&((uintptr_t)src&15u)==0) {
        alignas(16) BF input[8],output[8];
        *reinterpret_cast<uint4*>(input)=*reinterpret_cast<const uint4*>(src+i);
        #pragma unroll
        for(int j=0;j<8;++j)output[j]=BF(quant_qkv(__fdiv_rn(float(input[j]),scale)));
        *reinterpret_cast<uint4*>(dst+i)=*reinterpret_cast<const uint4*>(output);
    } else {
        #pragma unroll
        for(int j=0;j<8;++j)if(i+j<count)dst[i+j]=BF(quant_qkv(__fdiv_rn(float(src[i+j]),scale)));
    }

}
template<int BD,int V>
__global__ void delta_kernel(QdqCudaParams p) {
    // Match the qualified SASS: local FP32 FMA chain, then XOR additions.
    // V follows input-stride alignment; it is independent of packing lengths.
    constexpr int Lanes=BD/V<32?BD/V:32;
    int64_t row=((int64_t)blockIdx.x*128+threadIdx.x)/Lanes;
    int lane=threadIdx.x%Lanes;
    bool active=row<(int64_t)p.tq*p.hq;
    float value=0.f;
    #pragma unroll
    for(int j=0;j<BD/Lanes;++j) {
        int index=(BD/Lanes>1&&j<2)?1-j:j;
        int d=(index/V)*Lanes*V+lane*V+index%V;
        float a=active&&d<p.d?p.out32[row*p.d+d]:0.f;
        float b=active&&d<p.d?float(((const BF*)p.dout)[row*p.d+d]):0.f;
        value=j==0?__fmul_rn(a,b):__fmaf_rn(a,b,value);
    }
    #pragma unroll
    for(int stride=Lanes/2;stride>0;stride/=2)value=__fadd_rn(value,__shfl_xor_sync(0xffffffff,value,stride,Lanes));
    if(!active)return;
    if(lane==0) {
        p.delta[row]=value;
        if(p.metadata) {
            int64_t off=(row%p.hq)*p.tq+row/p.hq;
            ((float2*)p.metadata)[off]=make_float2(p.lse[off],value);
        }
    }
}
__global__ void reduce_kernel(QdqCudaParams p) {
    int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
    if(i>=(int64_t)p.tk*p.hk*p.d)return;
    int d=i%p.d,h=(i/p.d)%p.hk;int64_t token=i/(p.d*p.hk);
    float dk=0.f,dv=0.f;int group=p.hq/p.hk;
    for(int g=0;g<group;++g) {
        int64_t off=(token*p.hq+h*group+g)*p.d+d;
        dk=__fadd_rn(dk,p.dkp[off]);dv=__fadd_rn(dv,p.dvp[off]);
    }
    ((BF*)p.dk)[i]=BF(dk);((BF*)p.dv)[i]=BF(dv);
}
cudaError_t qdq_quantize(const QdqCudaParams& p,const void* q,const void* k,const void* v,bool* valid,cudaStream_t stream) {
    int64_t nq=(int64_t)p.tq*p.hq*p.d,nk=(int64_t)p.tk*p.hk*p.d;
    int64_t grid=(nq+1023)/1024+2*((nk+1023)/1024);
    quantize_kernel<<<grid?grid:1,128,0,stream>>>(p,(const BF*)q,(const BF*)k,(const BF*)v,valid);
    return cudaGetLastError();
}
template<int BD,int V>
void delta_launch(const QdqCudaParams& p,cudaStream_t stream,int64_t rows) {
    constexpr int Lanes=BD/V<32?BD/V:32,Rows=128/Lanes;
    delta_kernel<BD,V><<<(rows+Rows-1)/Rows,128,0,stream>>>(p);
}
template<int BD>
void delta_dimension(const QdqCudaParams& p,cudaStream_t stream,int64_t rows) {
    if constexpr(BD>=32)if(p.d%8==0){delta_launch<BD,8>(p,stream,rows);return;}
    if(p.d%4==0)delta_launch<BD,4>(p,stream,rows);
    else if(p.d%2==0)delta_launch<BD,2>(p,stream,rows);
    else delta_launch<BD,1>(p,stream,rows);
}
cudaError_t qdq_delta(const QdqCudaParams& p,cudaStream_t stream) {
    int64_t rows=(int64_t)p.tq*p.hq;if(!rows)return cudaSuccess;
    if(p.d<=16)delta_dimension<16>(p,stream,rows);
    else if(p.d<=32)delta_dimension<32>(p,stream,rows);
    else if(p.d<=64)delta_dimension<64>(p,stream,rows);
    else if(p.d<=128)delta_dimension<128>(p,stream,rows);
    else delta_dimension<256>(p,stream,rows);
    return cudaGetLastError();
}
cudaError_t qdq_reduce(const QdqCudaParams& p,cudaStream_t stream) {
    int64_t n=(int64_t)p.tk*p.hk*p.d;if(!n)return cudaSuccess;
    reduce_kernel<<<(n+255)/256,256,0,stream>>>(p);return cudaGetLastError();
}
