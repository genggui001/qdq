#include "common.cuh"
using namespace qdq_cuda;

// AOT exact-D256 path: retain one global base per operand and advance it
// across query tiles. Shared copy coordinates do not depend on sequence length.
struct DkvCopy256 {
    unsigned shared[4];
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
        for(int i=0;i<4;++i)
            shared[i]=unsigned(__cvta_generic_to_shared(dst+Mat<32,256>{}(row+8*i,col)));
    }
    __device__ __forceinline__ void issue(int start,int length) const {
        #pragma unroll
        for(int i=0;i<4;++i) {
            const BF* g=base+int64_t(8*i)*stride;
            int bytes=start+row+8*i<length?16:0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(shared[i]),"l"(g),"r"(bytes):"memory");
        }
    }
    __device__ __forceinline__ void advance() {base+=32*stride;}
};

// Exact D192 full-block copy: a 32x192 tile has three 16-byte
// segments per thread at 256 threads. Hoist their row/swizzle/global address
// calculations out of the query loop; advance each address by one query tile.
// The four-warp 32-row tail uses its separate six-segment copy helper.
struct DkvCopy192Full {
    unsigned shared[3];
    const BF* global[3];
    int row[3];
    int64_t step;
    bool aligned;
    __device__ __forceinline__ void init(BF* dst,const BF* src,int first,int heads,int h) {
        step=int64_t(32)*heads*192;
        aligned=((uintptr_t)src&15u)==0;
        #pragma unroll
        for(int i=0;i<3;++i) {
            unsigned index=(unsigned(threadIdx.x)+unsigned(i)*256)*8;
            unsigned r=index/192,c=index%192;
            row[i]=int(r);
            shared[i]=unsigned(__cvta_generic_to_shared(dst+Mat<32,192>{}(r,c)));
            global[i]=src+((int64_t(first)+r)*heads+h)*192+c;
        }
    }
    __device__ __forceinline__ void issue(int start,int length) const {
        #pragma unroll
        for(int i=0;i<3;++i) {
            int bytes=start+row[i]<length?16:0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(shared[i]),"l"(global[i]),"r"(bytes):"memory");
        }
    }
    __device__ __forceinline__ void advance() {
        #pragma unroll
        for(int i=0;i<3;++i)global[i]+=step;
    }
};

// Exact D192 four-warp tail: each thread owns six 16-byte Q/dO
// segments. Hoist their row/swizzle/global addresses outside the query loop.
struct DkvCopy192Tail {
    unsigned shared[6];
    const BF* global[6];
    int row[6];
    int64_t step;
    bool aligned;
    __device__ __forceinline__ void init(BF* dst,const BF* src,int first,int heads,int h) {
        step=int64_t(32)*heads*192;
        aligned=((uintptr_t)src&15u)==0;
        #pragma unroll
        for(int i=0;i<6;++i) {
            unsigned index=(unsigned(threadIdx.x)+unsigned(i)*128)*8;
            unsigned r=index/192,c=index%192;
            row[i]=int(r);
            shared[i]=unsigned(__cvta_generic_to_shared(dst+Mat<32,192>{}(r,c)));
            global[i]=src+((int64_t(first)+r)*heads+h)*192+c;
        }
    }
    __device__ __forceinline__ void issue(int start,int length) const {
        #pragma unroll
        for(int i=0;i<6;++i) {
            int bytes=start+row[i]<length?16:0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;"::"r"(shared[i]),"l"(global[i]),"r"(bytes):"memory");
        }
    }
    __device__ __forceinline__ void advance() {
        #pragma unroll
        for(int i=0;i<6;++i)global[i]+=step;
    }
};

// The exact D256/basic consumer uses Mat<64,32> and Trans<32,256>.
// Keep three lane-specific LDSM bases across query iterations, instead of
// re-forming the CuTe swizzle and transpose addresses at every GEMM.
struct DkvConsume256 {
    unsigned a0,a1,b0;
    template<class CA,class CB,class SA,class SB>
    __device__ __forceinline__ void init(CA ca,CB cb,SA sa,SB sb) {
        auto fa=ca.get_slice(threadIdx.x).partition_S(sa);
        auto fb=cb.get_slice(threadIdx.x).partition_S(sb);
        static_assert(decltype(size<1>(fa))::value==2 && decltype(size<2>(fa))::value==2);
        static_assert(decltype(size<1>(fb))::value==4 && decltype(size<2>(fb))::value==2);
        a0=unsigned(__cvta_generic_to_shared(&fa(0,0,0)));
        a1=unsigned(__cvta_generic_to_shared(&fa(0,0,1)));
        b0=unsigned(__cvta_generic_to_shared(&fb(0,0,0)));
        // Self-lane shuffles preserve the integer address but make its value
        // depend on a warp instruction issued before the query loop. This
        // prevents repeated layout rematerialization observed in candidate235.
        unsigned lane=unsigned(threadIdx.x)&31u;
        a0=__shfl_sync(0xffffffffu,a0,lane);
        a1=__shfl_sync(0xffffffffu,a1,lane);
        b0=__shfl_sync(0xffffffffu,b0,lane);
    }
    template<bool Value,class MM,class CA,class CB,class SA,class SB,class ACC>
    __device__ __forceinline__ void consume(MM mma,CA ca,CB cb,SA sa,SB sb,ACC& acc) const {
        auto thr=mma.get_slice(threadIdx.x);
        auto shape_a=shape(thr.partition_fragment_A(sa));auto shape_b=shape(thr.partition_fragment_B(sb));
        auto a=make_tensor<BF>(make_shape(get<0>(shape_a),get<1>(shape_a),_1{}));
        auto b=make_tensor<BF>(make_shape(get<0>(shape_b),get<1>(shape_b),_1{}));
        auto ta=ca.get_slice(threadIdx.x).retile_D(a);auto tb=cb.get_slice(threadIdx.x).retile_D(b);
        #pragma unroll
        for(int ki=0;ki<2;++ki) {
            #pragma unroll
            for(int j=0;j<2;++j) {
                auto r=recast<uint32_t>(ta(_,j,_0{}));
                static_assert(decltype(size(r))::value==4);
                unsigned addr=(ki?a1:a0)+j*2048;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
                    :"=r"(r(0)),"=r"(r(1)),"=r"(r(2)),"=r"(r(3)):"r"(addr));
            }
            #pragma unroll
            for(int j=0;j<4;++j) {
                auto r=recast<uint32_t>(tb(_,j,_0{}));
                static_assert(decltype(size(r))::value==4);
                unsigned addr=b0+j*4096+ki*2048+(Value?16384:0);
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3},[%4];"
                    :"=r"(r(0)),"=r"(r(1)),"=r"(r(2)),"=r"(r(3)):"r"(addr));
            }
            cute::gemm(mma,a(_,_,_0{}),b(_,_,_0{}),acc);
        }
    }
};

template<int BD,int Rows,bool Extras,bool Padded>
__device__ __forceinline__ void dkv_body(QdqCudaParams p,int qs,int ks,int qn,int kn,int tile,int nbase) {
    constexpr int BM=BD>128?32:64,NW=(BD>128 && Rows==64)?8:4,Threads=NW*32;
    bool head_first=((p.maxk+p.ln-1)/p.ln)*((p.ln+63)/64)<=65535;
    int h=head_first?blockIdx.x:blockIdx.y,kh=h/(p.hq/p.hk);
    const BF* Q=(const BF*)p.q+(int64_t)qs*p.hq*p.d;
    const BF* O=(const BF*)p.dout+(int64_t)qs*p.hq*p.d;
    const BF* K=(const BF*)p.k+(int64_t)ks*p.hk*p.d;
    const BF* V=(const BF*)p.v+(int64_t)ks*p.hk*p.d;
    extern __shared__ __align__(16) unsigned char storage[];
    BF* sk=(BF*)storage;BF* sv=sk+Rows*BD;BF* sq=sv+Rows*BD;BF* so=sq+BM*BD;BF* sp=so+BM*BD;
    float4* fields=(float4*)(sp+Rows*BM);
    auto sK=make_tensor(make_smem_ptr(sk),Mat<Rows,BD>{});auto sV=make_tensor(make_smem_ptr(sv),Mat<Rows,BD>{});
    auto sQ=make_tensor(make_smem_ptr(sq),Mat<BM,BD>{});auto sO=make_tensor(make_smem_ptr(so),Mat<BM,BD>{});
    auto sQt=make_tensor(make_smem_ptr(sq),Trans<BM,BD>{});auto sOt=make_tensor(make_smem_ptr(so),Trans<BM,BD>{});
    auto sP=make_tensor(make_smem_ptr(sp),Mat<Rows,BM>{});
    Mma<NW/2,2> prod;Mma<NW/4,4> cons;
    auto pc=prod.get_slice(threadIdx.x).partition_C(make_identity_tensor(Shape<Int<Rows>,Int<BM>>{}));
    auto cc=cons.get_slice(threadIdx.x).partition_C(make_identity_tensor(Shape<Int<Rows>,Int<BD>>{}));
    auto pa=make_tiled_copy_A(NormalCopy{},prod);auto pb=make_tiled_copy_B(NormalCopy{},prod);
    auto ca=make_tiled_copy_A(NormalCopy{},cons);auto cb=make_tiled_copy_B(TransCopy{},cons);
    auto dk=make_tensor<float>(shape(cc));auto dv=make_tensor<float>(shape(cc));clear(dk);clear(dv);
    float alpha=__fmul_rn(__fmul_rn(*p.qs,*p.ks),p.scale),vs=*p.vs;
    constexpr bool RawQK = BD == 256 && !Padded && !Extras;
    const float scale_log2 = RawQK ? qdq_d256::log2_scale(alpha) : 1.f;
    float slope=Extras&&p.slopes?p.slopes[blockIdx.z*p.slope_batch+h]:0.f;
    int nlimit=min(kn,(tile+1)*p.ln);
    stage<Rows,BD,Threads,Padded>(sk,K,nbase,nlimit,p.hk,kh,p.d);stage<Rows,BD,Threads,Padded>(sv,V,nbase,nlimit,p.hk,kh,p.d);wait_copy();
    int first=p.causal?max(0,nbase+qn-kn)/BM*BM:0;
    DkvCopy256 qcopy,ocopy;
    DkvCopy192Full qcopy192,ocopy192;
    DkvCopy192Tail qcopy192tail,ocopy192tail;
    if constexpr(BD==256&&!Padded) {
        qcopy.init(sq,Q,first,p.hq,h);ocopy.init(so,O,first,p.hq,h);
    } else if constexpr(BD==192 && Rows==64 && !Extras && !Padded) {
        qcopy192.init(sq,Q,first,p.hq,h);ocopy192.init(so,O,first,p.hq,h);
    } else if constexpr(BD==192 && Rows==32 && !Extras && !Padded) {
        qcopy192tail.init(sq,Q,first,p.hq,h);ocopy192tail.init(so,O,first,p.hq,h);
    }
    DkvConsume256 consumer256;
    if constexpr(BD==256 && !Extras && !Padded) consumer256.init(ca,cb,sP,sQt);
    for(int start=first;start<qn;start+=BM) {
        if constexpr(BD==256&&!Padded) {
            if(qcopy.aligned)qcopy.issue(start,qn);else stage<BM,BD,Threads,Padded>(sq,Q,start,qn,p.hq,h,p.d);
            if(ocopy.aligned)ocopy.issue(start,qn);else stage<BM,BD,Threads,Padded>(so,O,start,qn,p.hq,h,p.d);
        } else if constexpr(BD==192 && Rows==64 && !Extras && !Padded) {
            if(qcopy192.aligned)qcopy192.issue(start,qn);else stage<BM,BD,Threads,Padded>(sq,Q,start,qn,p.hq,h,p.d);
            if(ocopy192.aligned)ocopy192.issue(start,qn);else stage<BM,BD,Threads,Padded>(so,O,start,qn,p.hq,h,p.d);
        } else if constexpr(BD==192 && Rows==32 && !Extras && !Padded) {
            if(qcopy192tail.aligned)qcopy192tail.issue(start,qn);else stage<BM,BD,Threads,Padded>(sq,Q,start,qn,p.hq,h,p.d);
            if(ocopy192tail.aligned)ocopy192tail.issue(start,qn);else stage<BM,BD,Threads,Padded>(so,O,start,qn,p.hq,h,p.d);
        } else {
            stage<BM,BD,Threads,Padded>(sq,Q,start,qn,p.hq,h,p.d);stage<BM,BD,Threads,Padded>(so,O,start,qn,p.hq,h,p.d);
        }
        if(threadIdx.x<BM) {
            int m=start+threadIdx.x;float lse=CUDART_INF_F,delta=0.f,maximum=-CUDART_INF_F;
            if(m<qn) {lse=p.lse[(int64_t)h*p.tq+qs+m];delta=p.delta[(int64_t)(qs+m)*p.hq+h];}
            if(lse==-CUDART_INF_F)lse=CUDART_INF_F;
            if(m<qn&&tile*p.ln<kn&&(!p.causal||tile*p.ln<=m+kn-qn))maximum=p.history[((int64_t)tile*p.hq+h)*p.tq+qs+m];
            fields[threadIdx.x]=make_float4(lse,delta,maximum==-CUDART_INF_F?0.f:maximum,ex2(__fsub_rn(__fsub_rn(__fmul_rn(maximum,scale_log2),lse),8.f)));
        }
        wait_copy();
        auto raw=make_tensor<float>(shape(pc));clear(raw);stream_ss(prod,pa,pb,sK,sQ,raw);
        if constexpr((BD==192 || BD==256) && !Extras && !Padded) {
            // Check the entire physical tile, including the logical K edge.
            // A 32-row logical tail still uses 64 physical rows and must mask.
            const bool interior=nbase<=nlimit-Rows && start<=qn-BM &&
                (!p.causal || int64_t(nbase)+Rows-1<=int64_t(start)+kn-qn);
            if(interior) {
                if constexpr (!RawQK) {
                    #pragma unroll
                    for(int i=0;i<size(raw);++i)
                        raw(i)=__fmul_rn(__fmul_rn(raw(i),alpha),1.4426950408889634f);
                }
            } else {
                #pragma unroll
                for(int i=0;i<size(raw);++i) {
                    int r=get<0>(pc(i)),c=get<1>(pc(i));float deriv;
                    raw(i)=nbase+r<nlimit?score<false,RawQK>(raw(i),alpha,start+c,nbase+r,qn,kn,0.f,p,deriv):-CUDART_INF_F;
                }
            }
        } else {
            #pragma unroll
            for(int i=0;i<size(raw);++i) {
                if constexpr(!Extras) {
                    int r=get<0>(pc(i)),c=get<1>(pc(i));float deriv;
                    raw(i)=nbase+r<nlimit?score<false>(raw(i),alpha,start+c,nbase+r,qn,kn,0.f,p,deriv):-CUDART_INF_F;
                }
            }
        }
        auto dp=make_tensor<float>(shape(pc));clear(dp);stream_ss(prod,pa,pb,sV,sO,dp);
        auto ds=make_tensor<BF>(shape(pc));
        #pragma unroll
        for(int i=0;i<size(raw);++i) {
            int r=get<0>(pc(i)),c=get<1>(pc(i)),m=start+c,n=nbase+r;
            float deriv=1.f,sc=raw(i);
            if constexpr(Extras)sc=n<nlimit?score<true>(raw(i),alpha,m,n,qn,kn,slope,p,deriv):-CUDART_INF_F;
            float4 f=fields[c];float diff;
            if constexpr(Extras) {
                float grad=__fmul_rn(dp(i),vs);
                if(p.dropout>0)grad=keep(p,h,qs+m,n)?__fdividef(grad,1.f-p.dropout):0.f;
                diff=__fsub_rn(grad,f.y);
            } else diff=__fmaf_rn(dp(i),vs,-f.y);
            ds(i)=BF(__fmul_rn(__fmul_rn(ex2(__fsub_rn(__fmul_rn(sc,scale_log2),f.x)),diff),deriv));
            raw(i)=sc;
        }
        store_pairs<Mat<Rows,BM>>(sp,ds,pc);
        __syncthreads();
        if constexpr(BD==256 && !Extras && !Padded) consumer256.consume<false>(cons,ca,cb,sP,sQt,dk);
        else stream_ss(cons,ca,cb,sP,sQt,dk);
        __syncthreads();
        auto probs=make_tensor<BF>(shape(pc));
        #pragma unroll
        for(int i=0;i<size(raw);++i) {
            int r=get<0>(pc(i)),c=get<1>(pc(i));float4 f=fields[c];
            float prob=RawQK ? qdq_d256::weight(raw(i),f.z,scale_log2)
                             : ex2(__fadd_rn(__fsub_rn(raw(i),f.z),8.f));
            float pq=__fmul_rn(quant_p(prob),f.w);
            if constexpr(Extras)if(p.dropout>0)pq=keep(p,h,qs+start+c,nbase+r)?__fdividef(pq,1.f-p.dropout):0.f;
            probs(i)=BF(pq);
        }
        store_pairs<Mat<Rows,BM>>(sp,probs,pc);
        __syncthreads();
        if constexpr(BD==256 && !Extras && !Padded) consumer256.consume<true>(cons,ca,cb,sP,sOt,dv);
        else stream_ss(cons,ca,cb,sP,sOt,dv);
        __syncthreads();
        if constexpr(BD==256&&!Padded) {qcopy.advance();ocopy.advance();}
        else if constexpr(BD==192 && Rows==64 && !Extras && !Padded) {qcopy192.advance();ocopy192.advance();}
        else if constexpr(BD==192 && Rows==32 && !Extras && !Padded) {qcopy192tail.advance();ocopy192tail.advance();}
    }
    float scale=__fmul_rn(p.scale,*p.qs);
    #pragma unroll
    for(int i=0;i<size(dk);++i) {
        int n=nbase+get<0>(cc(i)),d=get<1>(cc(i));
        if(n<nlimit&&d<p.d) {int64_t off=((int64_t)(ks+n)*p.hq+h)*p.d+d;p.dkp[off]=__fmul_rn(dk(i),scale);p.dvp[off]=dv(i);}
    }
}
template<int BD,bool Extras,bool Padded>
__global__ __launch_bounds__(BD>128?256:128) void dkv_kernel(QdqCudaParams p) {
    int qs,ks,qn,kn;if(!lengths(p,blockIdx.z,qs,ks,qn,kn))return;
    int parts=(p.ln+63)/64;bool head_first=((p.maxk+p.ln-1)/p.ln)*parts<=65535;
    int idx=head_first?blockIdx.y:blockIdx.x,tile=idx/parts,sub=idx%parts,nbase=tile*p.ln+sub*64;
    if(nbase>=kn)return;
    // The eight-warp producer spans 64 K rows. A 32-row allocation would
    // alias its extra warp rows with other shared buffers. Keep 64 physical
    // rows for BD256 tails, and mask every access at the logical tile edge.
    if constexpr(BD>128)dkv_body<BD,64,Extras,Padded>(p,qs,ks,qn,kn,tile,nbase);
    else {
        if(p.ln-sub*64==32)dkv_body<BD,32,Extras,Padded>(p,qs,ks,qn,kn,tile,nbase);
        else dkv_body<BD,64,Extras,Padded>(p,qs,ks,qn,kn,tile,nbase);
    }
}
template<int BD,bool Extras,bool Padded>
cudaError_t launch_dkv(const QdqCudaParams& p,cudaStream_t s) {
    constexpr int BM=BD>128?32:64,Threads=BD>128?256:128;
    constexpr int smem=2*(2*64*BD+2*BM*BD+64*BM)+BM*16;
    auto fn=dkv_kernel<BD,Extras,Padded>;auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);if(err!=cudaSuccess)return err;
    int tiles=((p.maxk+p.ln-1)/p.ln)*((p.ln+63)/64);dim3 grid=tiles<=65535?dim3(p.hq,tiles,p.batch):dim3(tiles,p.hq,p.batch);
    fn<<<grid,Threads,smem,s>>>(p);return cudaGetLastError();
}

// D192 LN160: two full 64-row CTAs and one true 32-row four-warp CTA.
// The producer's Mma<2,2> spans 32 rows; all output rows retain query order.
template<bool Tail>
__global__ __launch_bounds__(Tail?128:256) void dkv192_tail_kernel(QdqCudaParams p) {
    int qs,ks,qn,kn;if(!lengths(p,blockIdx.z,qs,ks,qn,kn))return;
    bool head_first=((p.maxk+p.ln-1)/p.ln)*3<=65535;
    int idx=head_first?blockIdx.y:blockIdx.x;
    int tile=Tail?idx:idx/2;
    int nbase=tile*160+(Tail?128:(idx%2)*64);
    if(nbase>=kn)return;
    dkv_body<192,Tail?32:64,false,false>(p,qs,ks,qn,kn,tile,nbase);
}
template<bool Tail>
cudaError_t launch_dkv192_part(const QdqCudaParams& p,cudaStream_t s) {
    constexpr int Rows=Tail?32:64,Threads=Tail?128:256;
    constexpr int smem=2*(2*Rows*192+2*32*192+Rows*32)+32*16;
    auto fn=dkv192_tail_kernel<Tail>;
    auto err=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
    if(err!=cudaSuccess)return err;
    int logical=(p.maxk+159)/160,tiles=logical*(Tail?1:2);
    bool head_first=logical*3<=65535;
    dim3 grid=head_first?dim3(p.hq,tiles,p.batch):dim3(tiles,p.hq,p.batch);
    fn<<<grid,Threads,smem,s>>>(p);return cudaGetLastError();
}
cudaError_t launch_dkv192_split(const QdqCudaParams& p,cudaStream_t s) {
    auto err=launch_dkv192_part<false>(p,s);if(err!=cudaSuccess)return err;
    return launch_dkv192_part<true>(p,s);
}

cudaError_t qdq_dkv(const QdqCudaParams& p,cudaStream_t s,int sm_count) {
    if(!p.tk||!p.maxk)return cudaSuccess;
    // Actual packed K tokens give a lower bound on useful 32-row tail CTAs.
    // Do not use maxK * batch: padding and loose maximum hints overestimate work.
    // The split tail sustains two CTAs per SM; small query loops cannot amortize
    // the additional launch. All decisions remain runtime host dispatch.
    const int64_t tail_blocks=int64_t(p.tk/160)-(int64_t(p.batch)-1);
    if(p.d==192 && p.ln==160 && !extras(p) && p.tq>=2048 && p.maxq>=2048
       && tail_blocks>0 && tail_blocks*p.hq>=int64_t(2)*sm_count)
        return launch_dkv192_split(p,s);
    if(p.d<=64)return p.d==64 ? (extras(p)?launch_dkv<64,true,false>(p,s):launch_dkv<64,false,false>(p,s)) : (extras(p)?launch_dkv<64,true,true>(p,s):launch_dkv<64,false,true>(p,s));
    if(p.d<=128)return p.d==128 ? (extras(p)?launch_dkv<128,true,false>(p,s):launch_dkv<128,false,false>(p,s)) : (extras(p)?launch_dkv<128,true,true>(p,s):launch_dkv<128,false,true>(p,s));
    // Exact D192 is a finite AOT variant; sequence lengths stay runtime.
    if(p.d==192)return extras(p)?launch_dkv<192,true,false>(p,s):launch_dkv<192,false,false>(p,s);
    return p.d==256 ? (extras(p)?launch_dkv<256,true,false>(p,s):launch_dkv<256,false,false>(p,s)) : (extras(p)?launch_dkv<256,true,true>(p,s):launch_dkv<256,false,true>(p,s));
}
