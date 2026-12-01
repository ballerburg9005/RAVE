"""Non-diffusion causal transformer for HQ dual-rate continuous latents.

One global token per codec hop; a local autoregressive transformer emits
all fast subframes conditional on the sampled slow vector and global state.
Diagonal Gaussian mixtures give stochastic continuous outputs without
quantization, diffusion, or deterministic MSE-only generation.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


def unpack(z, slow_dim, fast_dim, factor):
    # HQ TransientEncoder.pack uses phase-major then channel-major order.
    return z[..., :slow_dim], z[..., slow_dim:].reshape(*z.shape[:-1], factor, fast_dim)


def pack(slow, fast):
    return torch.cat((slow, fast.flatten(-2)), dim=-1)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads or (width//heads)%2:
            raise ValueError("Even head dimension required")
        self.heads, self.d = heads, width//heads
        self.norm = nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False)
        self.qnorm, self.knorm = nn.RMSNorm(self.d), nn.RMSNorm(self.d)
        self.out = nn.Linear(width,width,bias=False)
        self.norm2 = nn.RMSNorm(width)
        self.up = nn.Linear(width,6*width,bias=False)
        self.down = nn.Linear(3*width,width,bias=False)
        self.register_buffer("freq", 10000.**(-torch.arange(0,self.d,2).float()/self.d),persistent=False)

    def rope(self,x,start):
        p = torch.arange(start,start+x.shape[-2],device=x.device,dtype=torch.float32)
        a = p[:,None]*self.freq.float()[None,:]
        c,s = a.cos().to(x.dtype),a.sin().to(x.dtype)
        u,v = x[...,::2],x[...,1::2]
        return torch.stack((u*c-v*s,u*s+v*c),dim=-1).flatten(-2)

    def forward(self,x,cache=None,position=0,limit=None):
        b,n,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,self.heads,self.d).permute(2,0,3,1,4)
        q=self.rope(self.qnorm(q).to(v.dtype),position)
        k=self.rope(self.knorm(k).to(v.dtype),position)
        if cache is not None:
            if n!=1:raise ValueError("Cached attention requires one new token")
            k=torch.cat((cache[0],k),dim=-2)
            v=torch.cat((cache[1],v),dim=-2)
        if limit is not None:
            k,v=k[:,:,-limit:],v[:,:,-limit:]
        y=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None)
        x=x+self.out(y.transpose(1,2).reshape(b,n,w))
        u,vv=self.up(self.norm2(x)).chunk(2,-1)
        return x+self.down(F.silu(u)*vv),(k,v)


class Mixture(nn.Module):
    """Joint mixture index, conditional diagonal Gaussian over coordinates."""
    def __init__(self,width,dim,components):
        super().__init__()
        self.dim,self.components=dim,components
        self.proj=nn.Linear(width,components*(1+2*dim))

    def forward(self,h):
        p=self.proj(h).float().reshape(*h.shape[:-1],self.components,1+2*self.dim)
        return p[...,0],p[...,1:1+self.dim],p[...,1+self.dim:].clamp(-5,3)

    @staticmethod
    def nll(params,target):
        logits,mu,ls=params
        logp=(-.5*((target.float().unsqueeze(-2)-mu)*(-ls).exp()).square()-ls
              -.5*math.log(2*math.pi)).sum(-1)
        return -torch.logsumexp(logits.log_softmax(-1)+logp,-1)/target.shape[-1]

    @staticmethod
    def mean(params):
        logits,mu,_=params
        return (logits.softmax(-1).unsqueeze(-1)*mu).sum(-2)

    @staticmethod
    def sample(params,temperature=1.,generator=None):
        logits,mu,ls=params
        if temperature<0:raise ValueError("Temperature must be nonnegative")
        if temperature==0:return Mixture.mean(params)
        idx=torch.multinomial((logits/temperature).softmax(-1).reshape(-1,logits.shape[-1]),1,generator=generator)
        idx=idx.reshape(*logits.shape[:-1],1,1).expand(*mu.shape[:-2],1,mu.shape[-1])
        mu,ls=mu.gather(-2,idx).squeeze(-2),ls.gather(-2,idx).squeeze(-2)
        return mu+ls.exp()*temperature*torch.randn(mu.shape,device=mu.device,generator=generator)


class MultiRateTransformer(nn.Module):
    def __init__(self,slow_dim=128,fast_dim=16,factor=16,width=256,layers=6,
                 local_width=128,local_layers=3,components=8,context=512):
        super().__init__()
        self.slow_dim,self.fast_dim,self.factor=slow_dim,fast_dim,factor
        self.dim=slow_dim+fast_dim*factor
        self.context=context
        self.config=dict(slow_dim=slow_dim,fast_dim=fast_dim,factor=factor,width=width,
                         layers=layers,local_width=local_width,local_layers=local_layers,
                         components=components,context=context)
        self.global_input=nn.Linear(self.dim,width)
        self.bos=nn.Parameter(torch.zeros(1,1,width))
        self.global_blocks=nn.ModuleList(Block(width,max(1,width//64)) for _ in range(layers))
        self.global_norm=nn.RMSNorm(width)
        self.slow_head=Mixture(width,slow_dim,components)
        self.local_context=nn.Linear(width,local_width,bias=False)
        self.local_slow=nn.Linear(slow_dim,local_width,bias=False)
        self.local_input=nn.Linear(fast_dim,local_width,bias=False)
        self.phase=nn.Parameter(torch.randn(1,factor,local_width)*.02)
        self.local_blocks=nn.ModuleList(Block(local_width,max(1,local_width//32)) for _ in range(local_layers))
        self.local_norm=nn.RMSNorm(local_width)
        self.fast_head=Mixture(local_width,fast_dim,components)

    def global_states(self,z):
        b,n,_=z.shape
        h=torch.cat((self.bos.expand(b,-1,-1),self.global_input(z[:,:-1])),1)
        for block in self.global_blocks:h,_=block(h)
        return self.global_norm(h)

    def local_params(self,h,slow,fast,history=True,current_slow=True):
        b,n,r,d=fast.shape
        # A whole slow block is a batch item for local attention, not a
        # sequence of 750 Hz positions in the global transformer.
        x=self.phase.expand(b*n,-1,-1)
        if history:
            x=x+self.local_context(h).reshape(b*n,1,-1)
            shifted=F.pad(fast[:,:,:-1],(0,0,1,0))
            x=x+self.local_input(shifted.reshape(b*n,r,d))
        if current_slow:x=x+self.local_slow(slow).reshape(b*n,1,-1)
        for block in self.local_blocks:x,_=block(x)
        params=self.fast_head(self.local_norm(x))
        return tuple(p.reshape(b,n,r,*p.shape[2:]) for p in params)

    def forward(self,z,history=True,current_slow=True):
        slow,fast=unpack(z,self.slow_dim,self.fast_dim,self.factor)
        h=self.global_states(z)
        return self.slow_head(h),self.local_params(h,slow,fast,history,current_slow)

    def loss(self,z,history=True,current_slow=True):
        slow,fast=unpack(z,self.slow_dim,self.fast_dim,self.factor)
        sp,fp=self(z,history,current_slow)
        return Mixture.nll(sp,slow).mean()+Mixture.nll(fp,fast).mean()

    @torch.no_grad()
    def generate(self,frames,batch=1,temperature=1.,generator=None,slow_guide=None):
        # Global KV cache: only one global position per slow block.
        # Local attention restarts each block and receives all prior blocks
        # via h. No future fast or slow values are available at inference.
        if slow_guide is not None and slow_guide.shape!=(batch,frames,self.slow_dim):
            raise ValueError("Incorrect slow guide shape")
        caches=[None]*len(self.global_blocks)
        h=self.bos.expand(batch,-1,-1)
        output=[]
        for i in range(frames):
            for j,block in enumerate(self.global_blocks):
                h,caches[j]=block(h,caches[j],i,self.context)
            state=self.global_norm(h)
            slow=Mixture.sample(self.slow_head(state),temperature,generator) if slow_guide is None else slow_guide[:,i:i+1]
            base=self.local_context(state)+self.local_slow(slow)
            lc=[None]*len(self.local_blocks)
            previous=torch.zeros(batch,1,self.fast_dim,device=h.device,dtype=h.dtype)
            fast=[]
            for phase in range(self.factor):
                x=base+self.phase[:,phase:phase+1]+self.local_input(previous)
                for j,block in enumerate(self.local_blocks):
                    x,lc[j]=block(x,lc[j],phase)
                previous=Mixture.sample(self.fast_head(self.local_norm(x)),temperature,generator)
                fast.append(previous)
            z=torch.cat((slow,torch.cat(fast,1).reshape(batch,1,-1)),dim=-1)
            output.append(z)
            h=self.global_input(z)
        return torch.cat(output,1)


def load_frozen(path,device):
    import asmr
    before=asmr.file_hash(path)
    ck=torch.load(path,map_location="cpu",weights_only=True)
    diagnostic="settings" in ck and "config" in ck["settings"]
    if diagnostic:
        ae=asmr.build_codec(ck["settings"]["config"]).to(device)
        ae.load_state_dict(ck["model"])
        ae.eval()
    else:
        ae=asmr.load_codec(path,device)
    if not getattr(ae,"transient_dim",0):
        raise ValueError("Requires a trained dual-rate microtransient codec")
    if ck.get("step",0)<1 or asmr.file_hash(path)!=before:
        raise ValueError("Requires a stable trained checkpoint")
    ae.requires_grad_(False)
    asmr.geometry(ae.sr,ae.hop,ae.dim)
    return ae,ck,before,diagnostic


def collect(a,ae,ck,diagnostic):
    import asmr
    import numpy as np
    from previews import choose_clips
    m,fingerprint=asmr.manifest(a.pcm,"pcm-v1")
    if m["sample_rate"]!=ae.sr:raise ValueError("PCM sample rate mismatch")
    original=ck["settings"]["cache"] if diagnostic else ck.get("cache")
    if original!=fingerprint and not (diagnostic and a.allow_new_pcm):raise ValueError("Use original codec PCM cache, or --allow-new-pcm for capacity diagnostic on a larger cache")
    n=math.ceil(a.clip_seconds*ae.sr/ae.hop)*ae.hop
    reports=ck.get("reports",[])
    seen={r["source"] for r in reports[0]["clips"]} if diagnostic and reports else set()
    # No exact capacity excerpt or source appears in probe validation.
    # Prefer original codec holdout for a production codec; for diagnostic
    # codec use independent recording groups among non-capacity sources.
    rows=[r for r in m["entries"] if r["source"] not in seen and r["frames"]>=n]
    if len({r["source"] for r in rows})<2:
        raise ValueError("Need at least two recordings outside the four capacity-test sources; expand PCM cache")
    tr,va=asmr.split_entries(rows,n,a.seed,set(ck["holdout"]) if not diagnostic else None)
    def encode(rows,count,seed):
        result=[];meta=[]
        for pcm,info in choose_clips(a.pcm,rows,n,count,seed):
            with torch.no_grad():
                z=ae.encode(torch.from_numpy(np.array(pcm[None],copy=True)).to(a.device))
            margin=math.ceil(ae.valid_margin/ae.hop)
            z=z[0,:,margin:-margin].T.contiguous().float().cpu()
            if len(z)<a.context+1:raise ValueError("Increase --clip-seconds for requested context and codec margins")
            if not torch.isfinite(z).all():raise ValueError("Nonfinite codec latents")
            result.append(z);meta.append(info)
        if not result:raise ValueError("No eligible probe clips")
        return torch.stack(result),meta
    tr_z,tr_meta=encode(tr,a.clips,a.seed+10)
    va_z,va_meta=encode(va,a.val_clips,a.seed+11)
    return tr_z,va_z,dict(train=tr_meta,validation=va_meta,excluded_capacity_sources=sorted(seen),pcm_hash=fingerprint)


def batch(z,b,n,rng,device):
    rows=[]
    for _ in range(b):
        i=rng.randrange(len(z));j=rng.randrange(z.shape[1]-n+1)
        rows.append(z[i,j:j+n])
    return torch.stack(rows).to(device)


@torch.no_grad()
def score(model,z):
    slow,fast=unpack(z,model.slow_dim,model.fast_dim,model.factor)
    result={}
    for name,history,current in [("full",True,True),("history_only",True,False),
                                 ("slow_only",False,True),("unconditional",False,False)]:
        sp,fp=model(z,history,current)
        result[name]=dict(fast_nll_nats_per_coordinate=float(Mixture.nll(fp,fast).mean()),
                          fast_mean_mse=float((Mixture.mean(fp)-fast).square().mean()))
    result["slow_nll_nats_per_coordinate"]=float(Mixture.nll(sp,slow).mean())
    flat=fast.flatten(1,2)
    result["previous_fast_mse"]=float((flat[:,1:]-flat[:,:-1]).square().mean())
    return result


def train(a):
    import asmr
    from training_report import auto_publish
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    ae,ck,codec_hash,diagnostic=load_frozen(a.codec,a.device)
    out=Path(a.output)
    if a.resume and not (out/"transformer.pt").exists():raise ValueError("No transformer checkpoint to resume")
    if not a.resume and out.exists() and any(out.iterdir()):raise ValueError("Choose a new output directory or --resume")
    if a.latent_cache:
        if diagnostic:raise ValueError("Capacity states require the PCM diagnostic path")
        from autoregressive_prior import ContiguousWindows
        m,fingerprint=asmr.read_cache(a.pcm)
        if m["codec_hash"]!=codec_hash or (m["sample_rate"],m["hop"],m["dim"])!=(ae.sr,ae.hop,ae.dim):
            raise ValueError("Latent cache must match exact frozen codec")
        tr_rows,va_rows=asmr.split_entries(m["entries"],1,a.seed,set(m["holdout"]))
        mean,std=asmr.stats(a.pcm,tr_rows)
        tr_loader=ContiguousWindows(a.pcm,tr_rows,a.context,a.seed+20,ae.hop)
        va_loader=ContiguousWindows(a.pcm,va_rows,a.context,a.seed+21,ae.hop)
        fixed=(va_loader.batch(a.val_clips)-mean)/std
        get_batch=lambda: ((tr_loader.batch(a.batch)-mean)/std).to(a.device)
        window_rng=tr_loader.rng
        meta=dict(latent_cache_hash=fingerprint,train_sources=sorted({r["source"] for r in tr_rows}),
                  validation_sources=sorted({r["source"] for r in va_rows}))
        train_count=len(tr_loader.segments);val_count=len(va_loader.segments)
    else:
        tr,va,meta=collect(a,ae,ck,diagnostic)
        mean=tr.mean((0,1));std=tr.std((0,1),unbiased=False).clamp_min(1e-4)
        tr=(tr-mean)/std;va=(va-mean)/std
        rng_windows=random.Random(a.seed+20)
        fixed=batch(va,a.val_clips,a.context,random.Random(a.seed+21),"cpu")
        get_batch=lambda: batch(tr,a.batch,a.context,rng_windows,a.device)
        window_rng=rng_windows
        train_count=len(tr);val_count=len(va)
    codec_geometry=dict(slow_dim=ae.base_dim,fast_dim=ae.transient_dim,factor=ae.hop//ae.transient_stride)
    del ae,ck
    config=dict(**codec_geometry,width=a.width,
                layers=a.layers,local_width=a.local_width,local_layers=a.local_layers,
                components=a.components,context=a.context)
    model=MultiRateTransformer(**config).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    rng=random.Random(a.seed+20)
    out.mkdir(parents=True,exist_ok=True)
    started=time.monotonic();step=0;reports=[]
    settings=dict(seed=a.seed,batch=a.batch,lr=a.lr,cohorts=meta,latent_cache=a.latent_cache)
    elapsed_before=0.
    if a.resume:
        saved=torch.load(out/"transformer.pt",map_location="cpu",weights_only=True)
        if saved["codec_hash"]!=codec_hash or saved["config"]!=config or saved["settings"]!=settings:
            raise ValueError("Resume requires same codec, data selection and model settings")
        torch.testing.assert_close(saved["mean"],mean);torch.testing.assert_close(saved["std"],std)
        model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
        rng.setstate(saved["rng"]);window_rng.setstate(saved["window_rng"])
        step=saved["step"];reports=saved["reports"];elapsed_before=saved["elapsed_seconds"]
        del saved
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}; train sequences {train_count}, validation {val_count}; diagnostic codec={diagnostic}",flush=True)
    def active():
        return (a.steps is None or step<a.steps) and (a.minutes is None or time.monotonic()-started<a.minutes*60)
    while active():
        model.train()
        x=get_batch()
        u=rng.random()
        history,current=(True,True) if u<.70 else ((False,True) if u<.82 else ((True,False) if u<.94 else (False,False)))
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=x.is_cuda and torch.cuda.is_bf16_supported()):
            loss=model.loss(x,history,current)
        if not torch.isfinite(loss):raise RuntimeError("Nonfinite transformer objective")
        loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step();step+=1
        if step==1 or step%a.every==0 or not active():
            model.eval()
            scores=score(model,fixed.to(a.device))
            report=dict(step=step,loss=float(loss.detach()),elapsed_seconds=elapsed_before+time.monotonic()-started,validation=scores)
            reports.append(report)
            asmr.atomic_json(out/"report.json",dict(codec_hash=codec_hash,diagnostic_codec=diagnostic,
                config=config,cohorts=meta,reports=reports))
            asmr.save_checkpoint(out/"transformer.pt",dict(kind="multirate-ar-v1",codec_hash=codec_hash,
                diagnostic_codec=diagnostic,config=config,step=step,model=model.state_dict(),mean=mean,std=std,
                optimizer=opt.state_dict(),settings=settings,rng=rng.getstate(),window_rng=window_rng.getstate(),
                reports=reports,elapsed_seconds=report["elapsed_seconds"]))
            print(report,flush=True)
            auto_publish()
    if asmr.file_hash(a.codec)!=codec_hash:raise RuntimeError("Codec changed during experiment")
    if not a.latent_cache and a.preview_seconds>0:
        ae,_,_,_=load_frozen(a.codec,a.device)
        n=min(va.shape[1],math.ceil(a.preview_seconds*ae.sr/ae.hop))
        target=va[:1,:n].to(a.device)
        slow,fast=unpack(target,model.slow_dim,model.fast_dim,model.factor)
        model.eval()
        g=torch.Generator(device=a.device).manual_seed(a.seed+30)
        with torch.no_grad():
            generated=model.generate(n,temperature=1.,generator=g,slow_guide=slow)
            for label,z in [("codec-reference",target),("slow-only-zero-fast",pack(slow,torch.zeros_like(fast))), ("real-slow-generated-fast",generated)]:
                z=z*std.to(a.device)+mean.to(a.device)
                if label=="slow-only-zero-fast":z[...,model.slow_dim:]=0
                y=ae.decode(z.transpose(1,2).contiguous(),noise=False)[0].T.cpu().numpy()
                asmr.write_audio(out/(label+".wav"),y)
    auto_publish(force=True)


def generate(a):
    import asmr
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    ae,_,codec_hash,diagnostic=load_frozen(a.codec,a.device)
    if codec_hash!=ck["codec_hash"]:raise ValueError("Wrong frozen codec")
    model=MultiRateTransformer(**ck["config"]).to(a.device).eval()
    model.load_state_dict(ck["model"])
    generator=torch.Generator(device=a.device).manual_seed(a.seed)
    n=math.ceil(a.seconds*ae.sr/ae.hop)
    with torch.no_grad():
        z=model.generate(n,temperature=a.temperature,generator=generator)
        z=z*ck["std"].to(a.device)+ck["mean"].to(a.device)
        y=ae.decode(z.transpose(1,2).contiguous(),noise=not diagnostic and not getattr(ae,"structure_only",False))[0].T.cpu().numpy()
    asmr.write_audio(a.output,y[:round(a.seconds*ae.sr)])
    if diagnostic:print("Diagnostic codec only; audio is not a production-quality assessment.",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    q=sub.add_parser("train");q.set_defaults(func=train)
    q.add_argument("pcm");q.add_argument("output");q.add_argument("--codec",required=True)
    q.add_argument("--resume",action="store_true")
    q.add_argument("--latent-cache",action="store_true",help="Use full prepared production latent cache instead of PCM diagnostic clips")
    q.add_argument("--allow-new-pcm",action="store_true",help="Allow larger PCM cache for capacity diagnostics; still exclude capacity source IDs")
    q.add_argument("--clip-seconds",type=float,default=12)
    q.add_argument("--clips",type=int,default=32);q.add_argument("--val-clips",type=int,default=8)
    q.add_argument("--context",type=int,default=128)
    q.add_argument("--width",type=int,default=192);q.add_argument("--layers",type=int,default=4)
    q.add_argument("--local-width",type=int,default=96);q.add_argument("--local-layers",type=int,default=2)
    q.add_argument("--components",type=int,default=8);q.add_argument("--batch",type=int,default=4)
    q.add_argument("--steps",type=int,help="Optional absolute update cap");q.add_argument("--minutes",type=float,help="Training minutes per invocation; default 10 when neither limit is supplied")
    q.add_argument("--preview-seconds",type=float,default=2,help="Held-out real slow guide + sampled fast audio diagnostic; zero disables")
    q.add_argument("--every",type=int,default=200);q.add_argument("--lr",type=float,default=2e-4)
    q=sub.add_parser("generate");q.set_defaults(func=generate)
    q.add_argument("checkpoint");q.add_argument("output");q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=float,default=6);q.add_argument("--temperature",type=float,default=1.)
    for q in sub.choices.values():
        q.add_argument("--seed",type=int,default=42);q.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if a.command=="train":
        if a.steps is None and a.minutes is None:a.minutes=10.
        if min(a.clips,a.val_clips,a.context,a.batch,a.every,a.layers,a.local_layers,a.components,a.width,a.local_width)<=0 or (a.steps is not None and a.steps<=0) or a.clip_seconds<=0 or a.lr<=0 or (a.minutes is not None and a.minutes<=0):
            p.error("Training sizes and budgets must be positive")
    elif a.seconds<=0 or a.temperature<0:
        p.error("Duration must be positive and temperature nonnegative")
    a.func(a)


if __name__=="__main__":
    main()
