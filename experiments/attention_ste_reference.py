"""Independent float64 online identity-STE graph; selected rows retain original positions.
No production emulation kernel, state or output is reused. Native FP8 row-major V,
num_splits=1, pack_gqa=False logical BN is independently transcribed from tile_size.h.
"""
import torch,math

def positive_e4m3(x):
 code=torch.arange(127,device=x.device,dtype=torch.int64)
 levels=torch.where(code<8,code.double()/512,torch.exp2((code//8-7).double())*(1+(code%8).double()/8))
 mid=(levels[:-1]+levels[1:])/2;v=x.detach().double().contiguous();i=torch.bucketize(v,mid);tie=(i<mid.numel())&(v==mid[i.clamp_max(mid.numel()-1)])
 i=i+(tie&((i%2)==1)).long();return levels[i].to(x.dtype)

def oracle(c,xs,ss,dy,selected,dtype=torch.float64):
 assert len(c['qlens'])==len(c['klens'])==1
 d=c['d'];hq,hk=c['hq'],c['hk'];sq,sk=c['qlens'][0],c['klens'][0];opts=c['options'];wl,wr=opts.get('window_size',(-1,-1));cap=opts.get('softcap',0.)
 if c['causal']:wr=0
 local=wl>=0 or (wr>=0 and not c['causal'])
 bn=160 if d<=64 else 128 if d<=96 else (192 if local and cap>0 else 224) if d<=128 else (128 if local and cap>0 else 160) if d<=192 else 64 if local else 128
 flat=[x.detach().reshape(-1,x.shape[-2],d) for x in xs]
 refs=[flat[0][selected].to(dtype).requires_grad_(),flat[1].to(dtype).requires_grad_(),flat[2].to(dtype).requires_grad_()]
 anchored=[]
 for r,s in zip(refs,ss):
  code=(r.detach().float()/s.detach().float()).clamp(-448,448).to(torch.float8_e4m3fn).to(dtype)
  anchored.append((code+(r-r.detach())/s.detach().to(dtype)).transpose(0,1))
 q,k,v=anchored;k=k.repeat_interleave(hq//hk,0);v=v.repeat_interleave(hq//hk,0)
 m=selected;center=m[:,None]+sk-sq;nr=m.numel();maximum=torch.full((hq,nr),-float('inf'),device=q.device,dtype=dtype);den=torch.zeros_like(maximum);acc=torch.zeros((hq,nr,d),device=q.device,dtype=dtype)
 alpha=(ss[0].double()*ss[1].double()*opts.get('softmax_scale',d**-.5)).to(dtype)
 for tile in reversed(range((sk+bn-1)//bn)):
  lo,hi=tile*bn,min((tile+1)*bn,sk);n=torch.arange(lo,hi,device=q.device);score=(q@k[:,lo:hi].transpose(-1,-2))*alpha
  if cap>0:score=cap*torch.tanh(score/cap)
  valid=torch.ones((nr,hi-lo),device=q.device,dtype=torch.bool)
  if c['causal']:valid&=n[None,:]<=center
  if wl>=0:valid&=n[None,:]>=center-wl
  if wr>=0:valid&=n[None,:]<=center+wr
  score=(score*math.log2(math.e)).masked_fill(~valid,-float('inf'))
  nm=torch.maximum(maximum,score.amax(-1)).detach();safe=torch.where(torch.isneginf(nm),0,nm);rescale=torch.exp2(maximum-safe).detach()
  e=torch.exp2(score-safe[...,None]+8);rounded=positive_e4m3(e) if dtype==torch.float64 else e.to(torch.float8_e4m3fn).to(dtype);eq=e+(rounded-e).detach()
  acc=acc*rescale[...,None]+eq@v[:,lo:hi];den=den*rescale+e.sum(-1);maximum=nm
 inv=torch.where(den>0,1/den.clamp_min(1e-30),0);y=(acc*(inv*ss[2].to(dtype))[...,None]).transpose(0,1)
 grad=torch.autograd.grad(y,refs,dy.reshape(sq,hq,d)[selected].to(dtype))
 lse=torch.where(den>0,(maximum+torch.log2(den)-8)*math.log(2),-float('inf'))
 return y.detach(),lse.detach(),[v.detach() for v in grad],bn
