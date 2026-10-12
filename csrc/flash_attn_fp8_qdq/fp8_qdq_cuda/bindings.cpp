#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <map>
#include <string>
#include <vector>
#include <climits>
#include <cmath>
#include "params.h"

namespace {
using Tensors=std::map<std::string,at::Tensor>;
// Named buffers keep the private C++ boundary auditable. No tensor value is
// copied to the host; scale/prefix validation is a CUDA operation.
void run(const std::string& operation,const Tensors& t,const std::vector<int64_t>& integers,
         const std::vector<double>& floats) {
    TORCH_CHECK(integers.size()==8&&floats.size()==3,"Invalid CUDA attention options");
    const auto& q=t.at("q");const auto& k=t.at("k");const auto& v=t.at("v");
    TORCH_CHECK(q.is_cuda(),"CUDA attention requires CUDA Q");
    c10::cuda::CUDAGuard guard(q.device());
    const auto* props=at::cuda::getDeviceProperties(q.get_device());
    TORCH_CHECK(props->major==8&&props->minor==0,"CUDA attention requires SM80");
    for(const auto& item:t) {
        const auto& x=item.second;
        TORCH_CHECK(x.is_cuda()&&x.device()==q.device()&&x.is_contiguous(),item.first," must be contiguous on the Q device");
    }
    for(const auto* x:{&q,&k,&v})TORCH_CHECK(x->dim()==3&&x->scalar_type()==at::kBFloat16,"Expected rank-3 BF16 QKV");
    TORCH_CHECK(k.sizes()==v.sizes()&&q.size(2)==k.size(2),"Invalid QKV shapes");
    TORCH_CHECK(q.size(0)<INT_MAX&&k.size(0)<INT_MAX&&q.size(1)>0&&q.size(1)<=65535&&k.size(1)>0&&q.size(1)%k.size(1)==0&&q.size(2)>0&&q.size(2)<=256,"Invalid CUDA attention dimensions");
    for(auto value:integers)TORCH_CHECK(value>=-1&&value<INT_MAX,"CUDA attention metadata out of range");
    QdqCudaParams p{};
    p.q=q.data_ptr();p.k=k.data_ptr();p.v=v.data_ptr();
    p.tq=q.size(0);p.tk=k.size(0);p.hq=q.size(1);p.hk=k.size(1);p.d=q.size(2);
    p.maxq=integers[0];p.maxk=integers[1];p.batch=integers[2];p.ln=integers[3];
    p.wl=integers[4];p.wr=integers[5];p.slope_batch=integers[6];p.causal=integers[7];
    p.scale=floats[0];p.dropout=floats[1];p.softcap=floats[2];
    TORCH_CHECK(p.batch>0&&p.batch<=65535&&p.maxq>=0&&p.maxk>=0&&p.maxq<INT_MAX-256&&p.maxk<INT_MAX-256,"Invalid batch or maximum length");
    TORCH_CHECK(p.ln==64||p.ln==128||p.ln==160||p.ln==192||p.ln==224,"Invalid logical FP8 tile");
    TORCH_CHECK(std::isfinite(p.scale)&&p.scale>0&&p.dropout>=0&&p.dropout<1&&std::isfinite(p.softcap)&&p.softcap>=0,"Invalid floating options");
    auto fp=[&](const char* name,int64_t count)->float* {
        auto it=t.find(name);if(it==t.end())return nullptr;
        TORCH_CHECK(it->second.scalar_type()==at::kFloat&&it->second.numel()==count,"Invalid FP32 buffer: ",name);
        return it->second.data_ptr<float>();
    };
    auto bf=[&](const char* name,int64_t count)->void* {
        auto it=t.find(name);if(it==t.end())return nullptr;
        TORCH_CHECK(it->second.scalar_type()==at::kBFloat16&&it->second.numel()==count,"Invalid BF16 buffer: ",name);
        return it->second.data_ptr();
    };
    p.qs=fp("qs",1);p.ks=fp("ks",1);p.vs=fp("vs",1);TORCH_CHECK(p.qs&&p.ks&&p.vs,"Missing scales");
    p.out=bf("out",q.numel());p.dout=bf("dout",q.numel());p.dq=bf("dq",q.numel());
    p.dk=bf("dk",k.numel());p.dv=bf("dv",v.numel());
    p.out32=fp("out32",q.numel());p.lse=fp("lse",(int64_t)p.tq*p.hq);
    p.history=fp("history",((int64_t)p.maxk+p.ln-1)/p.ln*p.hq*p.tq);
    p.delta=fp("delta",(int64_t)p.tq*p.hq);p.metadata=fp("metadata",(int64_t)p.hq*p.tq*2);
    p.dkp=fp("dkp",(int64_t)p.tk*p.hq*p.d);p.dvp=fp("dvp",(int64_t)p.tk*p.hq*p.d);
    p.slopes=fp("slopes",p.slope_batch?(int64_t)p.batch*p.hq:p.hq);
    if(t.count("cq")||t.count("ck")) {
        TORCH_CHECK(t.count("cq")&&t.count("ck"),"Both prefix arrays are required");
        for(const char* name:{"cq","ck"})TORCH_CHECK(t.at(name).scalar_type()==at::kInt&&t.at(name).dim()==1&&t.at(name).numel()==p.batch+1,"Invalid prefix buffer");
        p.cq=t.at("cq").data_ptr<int>();p.ck=t.at("ck").data_ptr<int>();
    } else TORCH_CHECK((int64_t)p.batch*p.maxq==p.tq&&(int64_t)p.batch*p.maxk==p.tk,"Invalid dense sizes");
    if(p.dropout>0) {
        TORCH_CHECK(t.count("seed")&&t.at("seed").scalar_type()==at::kLong&&t.at("seed").numel()==1,"Dropout seed required");
        p.seed=t.at("seed").data_ptr<int64_t>();
    }
    auto stream=at::cuda::getCurrentCUDAStream(q.get_device());
    if(operation=="quantize") {
        TORCH_CHECK(t.at("valid").scalar_type()==at::kBool&&t.at("valid").numel()==1,"Invalid validation flag");
        auto qi=bf("q_input",q.numel()),ki=bf("k_input",k.numel()),vi=bf("v_input",v.numel());
        TORCH_CHECK((qi||!q.numel())&&(ki||!k.numel())&&(vi||!v.numel()),"Input buffers required");
        C10_CUDA_CHECK(qdq_quantize(p,qi,ki,vi,t.at("valid").data_ptr<bool>(),stream));
    } else if(operation=="forward") {
        TORCH_CHECK((p.out&&p.lse)||!p.tq,"Output and LSE required");
        C10_CUDA_CHECK(qdq_fwd(p,stream));
    } else {
        TORCH_CHECK(operation=="backward"||operation=="delta"||operation=="dq"||operation=="dkv"||operation=="reduce","Unknown CUDA attention operation");
        TORCH_CHECK((p.dout&&p.out32&&p.lse&&p.delta&&p.dq)||!p.tq,"Backward query buffers required");
        TORCH_CHECK((p.dk&&p.dv&&p.dkp&&p.dvp)||!p.tk,"Backward KV buffers required");
        TORCH_CHECK(p.history||!p.tq||!p.tk,"Backward history required");
        if(operation=="backward"||operation=="delta")C10_CUDA_CHECK(qdq_delta(p,stream));
        if(operation=="backward"||operation=="dq")C10_CUDA_CHECK(qdq_dq(p,stream));
        if(operation=="backward"||operation=="dkv")C10_CUDA_CHECK(qdq_dkv(p,stream,props->multiProcessorCount));
        if(operation=="backward"||operation=="reduce")C10_CUDA_CHECK(qdq_reduce(p,stream));
    }
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("run",&run,pybind11::call_guard<pybind11::gil_scoped_release>());
}
