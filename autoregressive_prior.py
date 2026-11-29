"""Experimental causal continuous-token planner for the frozen hierarchy.

A causal transformer predicts the next PCA event with a conditional flow
head and predicts multi-horizon future summaries. The frozen hierarchy
renders a single continuous plan in overlapping acoustic windows.
"""
import argparse
import math
import random
import signal
import time
from collections import OrderedDict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import asmr
from flow_transformer import rotary,timestep_embedding
from hierarchical_prior import Hierarchy
from prior_utils import EMA,temporal_features
from monitor import Monitor
from progress import Progress


class ContiguousWindows:
    """Join adjacent chunks of one original source, never missing chunks."""
    def __init__(self,cache,rows,n,seed,hop):
        self.cache=Path(cache);self.n=n;self.rng=random.Random(seed)
        self.maps=OrderedDict();self.segments=[]
        grouped={}
        for row in rows:grouped.setdefault(row["source"],[]).append(row)
        for source,items in sorted(grouped.items()):
            current=[];end=None
            for row in sorted(items,key=lambda r:r["offset_samples"]):
                start=row["offset_samples"]
                # Cache encoding may drop fewer than hop samples per chunk.
                if current and not 0<=start-end<hop:
                    self.add(source,current);current=[]
                current.append(row);end=start+row["frames"]*hop
            if current:self.add(source,current)
        self.weights=[s[2]-n+1 for s in self.segments]
        if not self.segments:raise ValueError("No contiguous recordings long enough; reduce context or expand corpus")

    def add(self,source,rows):
        length=sum(r["frames"] for r in rows)
        if length>=self.n:self.segments.append((source,rows,length))

    def read(self,row):
        path=self.cache/row["file"]
        if path not in self.maps:
            self.maps[path]=np.load(path,mmap_mode="r",allow_pickle=False)
            if len(self.maps)>64:self.maps.popitem(last=False)
        else:self.maps.move_to_end(path)
        return self.maps[path]

    def window(self,segment,start):
        _,rows,_=segment
        parts=[];remaining=self.n
        for row in rows:
            if start>=row["frames"]:
                start-=row["frames"];continue
            take=min(remaining,row["frames"]-start)
            parts.append(np.array(self.read(row)[:,start:start+take].T,dtype=np.float32))
            remaining-=take;start=0
            if not remaining:break
        if remaining:raise RuntimeError("Truncated contiguous latent window")
        return torch.from_numpy(np.concatenate(parts,axis=0))

    def batch(self,b):
        return torch.stack([self.window(s,self.rng.randrange(s[2]-self.n+1))
                            for s in self.rng.choices(self.segments,weights=self.weights,k=b)])

    def cohort(self):
        result=[]
        for source in sorted({s[0] for s in self.segments}):
            choices=[s for s in self.segments if s[0]==source]
            s=self.rng.choices(choices,weights=[v[2]-self.n+1 for v in choices],k=1)[0]
            result.append(self.window(s,self.rng.randrange(s[2]-self.n+1)))
        return torch.stack(result)


class CausalBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.heads=width//64;self.d=64
        self.norm=nn.RMSNorm(width);self.qkv=nn.Linear(width,3*width)
        self.qnorm=nn.RMSNorm(self.d);self.knorm=nn.RMSNorm(self.d)
        self.out=nn.Linear(width,width)
        self.norm2=nn.RMSNorm(width);self.up=nn.Linear(width,6*width)
        self.down=nn.Linear(3*width,width)

    def forward(self,x):
        b,n,w=x.shape
        q,k,v=self.qkv(self.norm(x)).reshape(b,n,3,self.heads,self.d).permute(2,0,3,1,4).unbind(0)
        q=rotary(self.qnorm(q).to(v.dtype));k=rotary(self.knorm(k).to(v.dtype))
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(a.transpose(1,2).reshape(b,n,w))
        u,v=self.up(self.norm2(x)).chunk(2,-1)
        return x+self.down(F.silu(u)*v)


class Planner(nn.Module):
    def __init__(self,rank,width,layers,horizons,forecast=False):
        super().__init__()
        if width<64 or width%64:raise ValueError("Planner width must be a multiple of 64")
        self.rank=rank;self.width=width;self.horizons=tuple(horizons)
        self.input=nn.Sequential(nn.Linear(rank,width),nn.SiLU(),nn.Linear(width,width))
        self.bos=nn.Parameter(torch.zeros(1,1,width))
        self.blocks=nn.ModuleList(CausalBlock(width) for _ in range(layers))
        self.norm=nn.RMSNorm(width)
        self.time=nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width))
        self.noisy=nn.Linear(rank,width)
        self.velocity_head=nn.Sequential(nn.Linear(3*width,2*width),nn.SiLU(),
                                        nn.Linear(2*width,2*width),nn.SiLU(),nn.Linear(2*width,rank))
        nn.init.zeros_(self.velocity_head[-1].weight);nn.init.zeros_(self.velocity_head[-1].bias)
        self.future=nn.ModuleList(nn.Sequential(nn.Linear(width,width),nn.SiLU(),nn.Linear(width,2*rank)) for _ in horizons)
        self.forecast=nn.Embedding(len(horizons),width) if forecast else None

    def states(self,history):
        # state[i] sees tokens strictly BEFORE i. Last state predicts next.
        h=torch.cat((self.bos.expand(history.shape[0],-1,-1),self.input(history)),dim=1)
        for block in self.blocks:h=block(h)
        return self.norm(h)

    def velocity(self,context,z,t):
        te=self.time(timestep_embedding(t.reshape(-1),self.width)).reshape(*t.shape,self.width)
        return self.velocity_head(torch.cat((context,self.noisy(z),te),dim=-1))

    def loss(self,c,generator=None):
        b,n,d=c.shape
        state=self.states(c[:,:-1])
        t=torch.rand((b,n),device=c.device,generator=generator)
        if self.forecast is not None:
            # Half of training draws concentrate at high noise, where the
            # history must supply information instead of the noisy target.
            t=torch.where(torch.rand((b,n),device=c.device,generator=generator)<.5,.75+.25*t,t)
        z=torch.randn(c.shape,device=c.device,generator=generator)
        v=self.velocity(state,c*(1-t[...,None])+z*t[...,None],t)
        next_loss=(v.float()-(z-c)).square().mean()
        future_losses=[]
        # Predict future mean and RMS of fixed event targets; not a learned
        # target that can collapse. These heads are auxiliary, not sampled.
        c=c.float()
        cs=F.pad(c.cumsum(1),(0,0,1,0))
        sq=F.pad(c.square().cumsum(1),(0,0,1,0))
        for i,(h,head) in enumerate(zip(self.horizons,self.future)):
            if h>n:continue
            avg=(cs[:,h:]-cs[:,:-h])/h
            rms=((sq[:,h:]-sq[:,:-h])/h).clamp_min(1e-8).sqrt()
            target=torch.cat((avg,rms),-1)
            pred=head(state[:,:n-h+1]).float()
            term=(pred-target).square().mean()
            if self.forecast is not None and h>1:
                # Predict an actual future event, not only its average or RMS.
                # Same conditional flow head, explicit horizon conditioning.
                # Randomly sample up to 32 valid causal positions per horizon.
                count=min(32,n-h+1)
                pos=torch.randperm(n-h+1,device=c.device,generator=generator)[:count]
                target_event=c[:,pos+h-1]
                eps=torch.randn(target_event.shape,device=c.device,generator=generator)
                time=.75+.25*torch.rand((b,count),device=c.device,generator=generator)
                noisy=target_event*(1-time[...,None])+eps*time[...,None]
                context=state[:,pos]+self.forecast.weight[i]
                direct=self.velocity(context,noisy,time)
                term=term+(direct.float()-(eps-target_event)).square().mean()
            future_losses.append(term)
        return next_loss,torch.stack(future_losses).mean()

    @torch.inference_mode()
    def plan(self,tokens,context,steps,seed,device,temperature=1.):
        g=torch.Generator(device=device).manual_seed(seed)
        result=[]
        for i in range(tokens):
            recent=result[-context+1:] if context>1 else []
            history=torch.stack(recent,dim=1) if recent else torch.empty(1,0,self.rank,device=device)
            h=self.states(history)[:,-1]
            x=torch.randn((1,self.rank),device=device,generator=g)*temperature
            for k in range(steps,0,-1):
                t=torch.full((1,),k/steps,device=device)
                v=self.velocity(h,x,t)
                proposal=x-v/steps
                v2=self.velocity(h,proposal,torch.full_like(t,(k-1)/steps))
                x=x-(v+v2)/(2*steps)
            result.append(x)
        return torch.cat(result,0)

    @torch.no_grad()
    def history_test(self,c,recent,seed):
        b,n,d=c.shape
        if n<=recent+3:return None
        g=torch.Generator(device=c.device).manual_seed(seed)
        scores=[]
        # Several held-out target positions, rather than one endpoint.
        positions=sorted(set(round(v) for v in torch.linspace(max(recent+2,n//2),n-1,4).tolist()))
        for end in positions:
            history=c[:,:end];target=c[:,end]
            old=history.shape[1]-recent
            if old<2:continue
            # Permute 4-event blocks (local order retained inside blocks)
            # while preserving the entire recent suffix.
            chunks=list(history[:,:old].split(4,dim=1))
            if len(chunks)>1:
                order=torch.randperm(len(chunks),device=c.device,generator=g).tolist()
                if order==list(range(len(chunks))):order=order[1:]+order[:1]
                past=torch.cat([chunks[i] for i in order],1)
            else:past=history[:,:old].flip(1)
            disrupted=torch.cat((past,history[:,old:]),1)
            t=torch.full((b,),.95,device=c.device)
            noise=torch.randn(target.shape,device=c.device,generator=g)
            x=target*.05+noise*.95
            def err(hist):
                h=self.states(hist)[:,-1]
                return (self.velocity(h,x,t).float()-(noise-target)).square().mean()
            good=err(history);bad=err(disrupted)
            scores.append(torch.stack((good,bad,bad-good)))
        return tuple(float(v) for v in torch.stack(scores).mean(0)) if scores else None


@torch.inference_mode()
def render_detail(hierarchy,plan,window,overlap,steps,seed):
    """One uninterrupted plan; preserve already generated acoustic prefixes."""
    device=plan.device;block=hierarchy.block;dim=hierarchy.dim
    if window<=overlap or overlap<1:raise ValueError("Invalid acoustic overlap")
    result=[];cursor=0;previous=None;i=0
    while cursor<len(plan):
        lo=0 if previous is None else cursor-overlap
        guide=hierarchy.guide(plan[None,lo:min(len(plan),lo+window)])
        p=0 if previous is None else overlap*block
        known=torch.arange(guide.shape[1],device=device)[None,:]<p
        prefix=None if previous is None else previous[:,-p:]
        residual=None if prefix is None else prefix-guide[:,:p]
        g=torch.Generator(device=device).manual_seed(seed+i)
        x=hierarchy.project(torch.randn(guide.shape,device=device,generator=g))
        def keep(v):
            return v if residual is None else torch.cat((residual,v[:,p:]),1)
        x=keep(x)
        def vel(v,t):
            return hierarchy.project(hierarchy.detail(v,torch.full((1,),t,device=device),known,guide))
        for k in range(steps,0,-1):
            v=vel(x,k/steps);proposal=keep(x-v/steps)
            x=keep(x-(v+vel(proposal,(k-1)/steps))/(2*steps))
        y=guide+hierarchy.project(x)
        if prefix is not None:y=torch.cat((prefix,y[:,p:]),1)
        result.append(y[0,p:]);cursor=lo+y.shape[1]//block
        previous=y;i+=1
    return torch.cat(result,0)


def frozen(path,device):
    digest=asmr.file_hash(path)
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("kind")!="hierarchy-v1" or ck["step"]<1:raise ValueError("Expected trained hierarchy")
    if asmr.file_hash(path)!=digest:raise ValueError("Hierarchy changed; copy a stable checkpoint")
    h=Hierarchy(ck["config"]).to(device).eval().requires_grad_(False)
    h.load_state_dict(ck["ema"])
    return h,ck,digest


def train(a):
    asmr.check_checkpoint(a)
    m,fingerprint=asmr.read_cache(a.cache)
    h,hck,digest=frozen(a.hierarchy,a.device)
    if hck["cache"]!=fingerprint or hck["codec_hash"]!=asmr.file_hash(a.codec):
        raise ValueError("Hierarchy, latent cache and frozen codec must match")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    seconds=h.block*asmr.HOP/asmr.SR
    n=max(4,math.ceil(a.seconds/seconds))
    horizons=sorted({1,*[max(1,round(s/seconds)) for s in (3,10,30,100,300) if round(s/seconds)<n-1]})
    config=dict(rank=h.rank,width=a.width,layers=a.layers,horizons=horizons,forecast=not a.no_forecast)
    rows=m["entries"];hold=set(m["holdout"])
    tr=[r for r in rows if r["source"] not in hold];va=[r for r in rows if r["source"] in hold]
    sampler=ContiguousWindows(a.cache,tr,n*h.block,a.seed+1,asmr.HOP)
    valid=ContiguousWindows(a.cache,va,n*h.block,a.seed+2,asmr.HOP)
    mean=hck["mean"].to(a.device);std=hck["std"].to(a.device)
    def tokens(x):
        with torch.no_grad():return h.split((x.to(a.device)-mean)/std)[0]
    fixed=tokens(valid.cohort())
    model=Planner(**config).to(a.device);opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0
    settings=dict(config=config,context=n,batch=a.batch,seed=a.seed,cache=fingerprint,hierarchy_hash=digest,lr=a.lr,aux_weight=a.aux_weight)
    if a.resume:
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if ck.get("kind")!="ar-flow-v1" or ck["settings"]!=settings:raise ValueError("Resume requires identical settings and frozen hierarchy")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        step=ck["step"];sampler.rng.setstate(ck["window_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(ck["cuda_rng"],a.device)
    ema=EMA(model)
    if a.resume:ema.load_state_dict(ck["ema"]);del ck
    ae=asmr.load_codec(a.codec,a.device)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard)
    start=time.monotonic();initial=step;last=start
    progress=Progress(step,a.steps,start,a.minutes,10)
    stop,previous=asmr.stop_handler()
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    print(f"Causal planner: {n*seconds:.2f}s / {n} event tokens, horizons={[round(v*seconds,2) for v in horizons]}s; {sum(p.numel() for p in model.parameters()):,} parameters; {len({s[0] for s in sampler.segments})}/{len({s[0] for s in valid.segments})} train/held-out sources",flush=True)
    def save():
        asmr.save_checkpoint(a.checkpoint,dict(kind="ar-flow-v1",settings=settings,step=step,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
            window_rng=sampler.rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    @torch.no_grad()
    def preview():
        g=torch.Generator(device=a.device).manual_seed(a.seed+3)
        v,f=ema.model.loss(fixed,g)
        metrics=dict(step=step,val=float(v),future_val=float(f),elapsed_seconds=time.monotonic()-start)
        for s in (3,10,30,60,100):
            recent=max(1,round(s/seconds))
            r=ema.model.history_test(fixed,recent,a.seed+4)
            if r is not None:
                for label,x in zip(("correct","disrupted","gain"),r):
                    monitor.scalars(step,**{f"history_validation/preserve_{s}s/{label}":x})
        monitor.scalars(step,**{"validation/loss":float(v),"validation/future":float(f)})
        asmr.append_log(a.checkpoint,metrics)
        print(f"step={step} next-event val={float(v):.5f} future val={float(f):.5f}",flush=True)
        window=hck["frames"]//h.block
        overlap=max(1,window//3)
        requested=math.ceil(a.preview_seconds/seconds)
        full=window+math.ceil(max(0,requested-window)/(window-overlap))*(window-overlap)
        p=ema.model.plan(full,n,a.preview_steps,a.seed+5,a.device)
        x=render_detail(h,p,window,overlap,a.detail_steps,a.seed+6)[:requested*h.block]
        monitor.scalars(step,**{"generated_latents/"+k:v for k,v in temporal_features(x[None],asmr.SR/asmr.HOP).items()})
        def event_metrics(z):
            # Event-rate observations cannot resolve sub-event lags.
            centered=z.float()-z.float().mean(1,keepdim=True)
            out={"std":float(z.float().std(unbiased=False))}
            for lag in (1,2,4,8,16,32,64):
                if lag>=z.shape[1]:continue
                a,b=centered[:,:-lag],centered[:,lag:]
                out[f"correlation_lag_{lag}_events"]=float((a*b).mean()/(a.square().mean()*b.square().mean()).sqrt().clamp_min(1e-8))
            return out
        monitor.scalars(step,**{"reference_events/"+k:v for k,v in event_metrics(fixed).items()})
        monitor.scalars(step,**{"generated_events/"+k:v for k,v in event_metrics(p[None,:requested]).items()})
        z=(x*std+mean).T.cpu().numpy()
        y=asmr.decode_blocks(ae,z)[:round(a.preview_seconds*asmr.SR)]
        out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
        asmr.write_audio(out/f"step-{step}.wav",y);monitor.audio("audio/generated",y,asmr.SR,step)
    try:
        while asmr.training_active(a,step,start,stop):
            c=tokens(sampler.batch(a.batch));opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=c.device.type,dtype=torch.bfloat16,enabled=bf16):
                v,f=model.loss(c);loss=v+a.aux_weight*f
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite planner loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
            step+=1;ema.update(model,step)
            if step%20==0:monitor.scalars(step,**{"train/loss":loss.detach().item(),"train/next":v.detach().item(),"train/future":f.detach().item()})
            progress.report(step,a.every,last)
            if step==initial+1 or step%a.every==0 or time.monotonic()-last>=300:
                save();preview();last=time.monotonic()
        if step>initial:save()
    finally:
        monitor.close();signal.signal(signal.SIGINT,previous)


@torch.inference_mode()
def generate(a):
    h,hck,digest=frozen(a.hierarchy,a.device)
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if ck.get("kind")!="ar-flow-v1" or ck["settings"]["hierarchy_hash"]!=digest:raise ValueError("Planner requires exact frozen hierarchy")
    if hck["codec_hash"]!=asmr.file_hash(a.codec):raise ValueError("Wrong codec")
    asmr.geometry(hck["sample_rate"],hck["hop"],hck["dim"])
    model=Planner(**ck["settings"]["config"]).to(a.device).eval();model.load_state_dict(ck["ema"])
    total=asmr.frames(a.seconds);n=math.ceil(total/h.block)
    w=hck["frames"]//h.block
    overlap=max(1,min(w-1,round(a.overlap*asmr.SR/asmr.HOP/h.block)))
    # Never give the frozen detail model an unexpectedly short final window.
    full=w+math.ceil(max(0,n-w)/(w-overlap))*(w-overlap)
    p=model.plan(full,ck["settings"]["context"],a.steps,a.seed,a.device,a.temperature)
    x=render_detail(h,p,w,overlap,a.detail_steps,a.seed+1)[:total]
    p=p[:n]
    z=(x*hck["std"].to(a.device)+hck["mean"].to(a.device)).T.cpu().numpy()
    ae=asmr.load_codec(a.codec,a.device);y=asmr.decode_blocks(ae,z)[:round(a.seconds*asmr.SR)]
    out=Path(a.output);asmr.write_audio(out,y)
    np.save(out.with_suffix(".latents.npy"),z);np.save(out.with_suffix(".plan.npy"),p.cpu().numpy())
    asmr.atomic_json(out.with_suffix(".json"),dict(kind="ar-flow-v1",checkpoint_step=ck["step"],hierarchy_hash=digest,
        codec_hash=hck["codec_hash"],seed=a.seed,seconds=len(y)/asmr.SR,planner_steps=a.steps,detail_steps=a.detail_steps,temperature=a.temperature))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.set_defaults(fn=train);t.add_argument("cache");t.add_argument("checkpoint")
    t.add_argument("--seconds",type=asmr.positive,default=360);t.add_argument("--width",type=asmr.integer,default=512)
    t.add_argument("--layers",type=asmr.integer,default=12);t.add_argument("--batch",type=asmr.integer,default=8)
    t.add_argument("--no-forecast",action="store_true",help="Ablation: auxiliary summary targets only")
    t.add_argument("--lr",type=asmr.positive,default=3e-4);t.add_argument("--aux-weight",type=asmr.positive,default=.3)
    t.add_argument("--steps",type=asmr.integer);t.add_argument("--minutes",type=asmr.positive)
    t.add_argument("--every",type=asmr.integer,default=2000);t.add_argument("--preview-steps",type=asmr.integer,default=16)
    t.add_argument("--preview-seconds",type=asmr.positive,default=120)
    t.add_argument("--resume",action="store_true");t.add_argument("--no-tensorboard",action="store_true")
    g=sub.add_parser("generate");g.set_defaults(fn=generate);g.add_argument("checkpoint");g.add_argument("output")
    g.add_argument("--seconds",type=asmr.positive,default=360);g.add_argument("--steps",type=asmr.integer,default=32)
    g.add_argument("--overlap",type=asmr.positive,default=20);g.add_argument("--temperature",type=asmr.positive,default=1.)
    for q in (t,g):
        q.add_argument("--hierarchy",required=True);q.add_argument("--codec",required=True)
        q.add_argument("--detail-steps",type=asmr.integer,default=32);q.add_argument("--device",default="cuda");q.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():p.error("CUDA unavailable")
    a.fn(a)

if __name__=="__main__":main()
