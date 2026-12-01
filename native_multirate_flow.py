"""Native-rate conditional multirate rectified flow, without PCA or diagonal GMM.
Separate slow structural and fast detail distributions on the exact frozen codec.
A bounded short-context acoustic baseline, not yet a session planner.
"""
import argparse
import math
import random
import signal
import time
from pathlib import Path

import torch
from torch import nn

import asmr
from flow_transformer import FlowTransformer, timestep_embedding
from prior_utils import EMA, temporal_features
from progress import Progress
from monitor import Monitor


class FastFlow(FlowTransformer):
    """Joint fast-block velocity with clean slow guidance and native fast adjacency."""
    def __init__(self, slow_dim, fast_dim, factor, width, layers):
        packed = fast_dim * factor
        if width < packed:
            raise ValueError("Fast velocity head must span all packed coordinates")
        super().__init__(width, layers, packed, 1, True)
        self.fast_dim, self.factor = fast_dim, factor
        self.guide = nn.Linear(slow_dim, width)
        # Shared local filters see consecutive 750 Hz subframes, including
        # across slow-frame boundaries. The unfiltered full-rank input remains.
        self.local = nn.Conv1d(fast_dim, 32, 5, padding=2)
        self.local_proj = nn.Linear(32 * factor, width, bias=False)

    def forward(self, x, t, known, slow):
        b, n, d = x.shape
        if d != self.dim or slow.shape[:2] != (b, n):
            raise ValueError("Invalid multirate conditioning geometry")
        local = self.local(x.reshape(b, n*self.factor, self.fast_dim).transpose(1, 2))
        local = local.transpose(1, 2).reshape(b, n, self.factor*32)
        h = self.input(x) + self.guide(slow) + self.local_proj(local)
        h = h + self.mask_embedding(known.float()[..., None])
        c = self.time(timestep_embedding(t, self.width))
        for block in self.blocks:
            h = block(h, c)
        shift, scale = self.final_mod(c).chunk(2, -1)
        return self.output(self.final_norm(h)*(1+scale[:,None])+shift[:,None])


class NativeFlow(nn.Module):
    def __init__(self, slow_dim=128, fast_dim=16, factor=16, slow_width=256,
                 fast_width=384, layers=4):
        super().__init__()
        self.slow_dim, self.fast_dim, self.factor = slow_dim, fast_dim, factor
        self.dim = slow_dim + fast_dim*factor
        if slow_width < slow_dim:
            raise ValueError("Slow velocity head must span all coordinates")
        self.slow = FlowTransformer(slow_width, layers, slow_dim, 1, True)
        self.fast = FastFlow(slow_dim, fast_dim, factor, fast_width, layers)

    def loss(self, x, generator=None, prefix=True, reverse=False):
        b, n, d = x.shape
        if d != self.dim or n < 4:
            raise ValueError("Bad latent window")
        device = x.device
        slow, fast = x.split((self.slow_dim, self.dim-self.slow_dim), -1)
        if prefix:
            lengths = torch.randint(max(1,n//4), max(2,3*n//4+1), (b,), device=device, generator=generator)
            lengths = lengths*(torch.rand(b,device=device,generator=generator)<.5)
        else:
            lengths = torch.zeros(b,device=device,dtype=torch.long)
        known = torch.arange(n,device=device)[None,:] < lengths[:,None]
        def error(clean, predict):
            t = torch.rand(b,device=device,generator=generator)
            noise = torch.randn(clean.shape,device=device,generator=generator)
            mixed = torch.where(known[...,None],clean,clean*(1-t[:,None,None])+noise*t[:,None,None])
            pred = predict(mixed,t).float()
            return ((pred-(noise-clean)).square()*(~known[...,None])).sum()/((~known).sum()*clean.shape[-1])
        ls = error(slow,lambda x,t:self.slow(x,t,known))
        lf = error(fast,lambda x,t:self.fast(x,t,known,slow.flip(1) if reverse else slow))
        return ls,lf

    @torch.inference_mode()
    def sample(self, frames, steps, seed, device, prefix=None, slow_guide=None):
        p = 0 if prefix is None else prefix.shape[0]
        if prefix is not None and (prefix.shape != (p,self.dim) or not 0<p<frames):
            raise ValueError("Invalid continuation prefix")
        known = (torch.arange(frames,device=device)[None,:]<p)
        def solve(dim, velocity, seed, observed):
            rng = torch.Generator(device=device).manual_seed(seed)
            x = torch.randn(1,frames,dim,device=device,generator=rng)
            def keep(v):
                return v if observed is None else torch.cat((observed[None],v[:,p:]),1)
            def vel(v,t):
                with torch.autocast(device_type=v.device.type,dtype=torch.bfloat16,
                                    enabled=v.is_cuda and torch.cuda.is_bf16_supported()):
                    return velocity(v,torch.full((1,),t,device=device)).float()
            x = keep(x)
            for i in range(steps,0,-1):
                v = vel(x,i/steps)
                proposal = keep(x-v/steps)
                x = keep(x-(v+vel(proposal,(i-1)/steps))/(2*steps))
            return x
        if slow_guide is not None:
            if slow_guide.shape != (frames,self.slow_dim) or prefix is not None:
                raise ValueError("Oracle slow guide must be a complete window without prefix")
            slow = slow_guide[None]
        else:
            slow = solve(self.slow_dim,lambda x,t:self.slow(x,t,known),seed,
                         None if prefix is None else prefix[:,:self.slow_dim])
        fast = solve(self.dim-self.slow_dim,lambda x,t:self.fast(x,t,known,slow),seed+1000003,
                     None if prefix is None else prefix[:,self.slow_dim:])
        return torch.cat((slow,fast),-1)[0]

    @torch.inference_mode()
    def session(self, context, total, overlap, steps, seed, device):
        previous = self.sample(context,steps,seed,device)
        parts = [previous]; length=context; i=1
        while length<total:
            previous=self.sample(context,steps,seed+i,device,previous[-overlap:])
            parts.append(previous[overlap:]); length+=context-overlap; i+=1
        return torch.cat(parts,0)[:total]


def train(a):
    from training_report import auto_publish
    asmr.check_checkpoint(a)
    m,fingerprint=asmr.read_cache(a.cache)
    digest=asmr.file_hash(a.codec)
    if digest!=m["codec_hash"]:
        raise ValueError("Use exact frozen codec for prepared cache")
    ae=asmr.load_codec(a.codec,a.device).requires_grad_(False)
    if not getattr(ae,"transient_dim",0) or not getattr(ae,"structure_only",False):
        raise ValueError("Requires the deterministic dual-rate codec")
    if (ae.sr,ae.hop,ae.dim)!=(m["sample_rate"],m["hop"],m["dim"]):
        raise ValueError("Codec/cache geometry mismatch")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    n=a.context
    tr,va=asmr.split_entries(m["entries"],n,a.seed,set(m["holdout"]))
    mean,std=[v.to(a.device) for v in asmr.stats(a.cache,tr)]
    windows=asmr.Windows(a.cache,tr,n,a.seed+1)
    # One fixed held-out window per recording; select a stable diverse panel.
    cohort,_=asmr.history_cohort(a.cache,va,n,a.seed+2)
    order=list(range(len(cohort)));random.Random(a.seed+3).shuffle(order)
    fixed=(cohort[order[:min(a.val_clips,len(order))]].to(a.device)-mean)/std
    del cohort
    config=dict(slow_dim=ae.base_dim,fast_dim=ae.transient_dim,factor=ae.hop//ae.transient_stride,
                slow_width=a.slow_width,fast_width=a.fast_width,layers=a.layers)
    model=NativeFlow(**config).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    settings=dict(config=config,context=n,cache=fingerprint,codec_hash=digest,batch=a.batch,
                  seed=a.seed,lr=a.lr,val_clips=a.val_clips)
    step=0;elapsed_before=0.
    if a.resume:
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if ck.get("kind")!="native-multirate-flow-v1" or ck["settings"]!=settings:
            raise ValueError("Resume requires identical codec, cache, model and data settings")
        torch.testing.assert_close(ck["mean"],mean.cpu());torch.testing.assert_close(ck["std"],std.cpu())
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        step=ck["step"];elapsed_before=ck["elapsed_seconds"]
        windows.rng.setstate(ck["window_rng"]);torch.set_rng_state(ck["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(ck["cuda_rng"],a.device)
    ema=EMA(model)
    if a.resume:ema.load_state_dict(ck["ema"]);del ck
    print(f"Native multirate flow: {n*ae.hop/ae.sr:.2f}s; slow {ae.base_dim}, fast {ae.dim-ae.base_dim}; {sum(p.numel() for p in model.parameters()):,} parameters",flush=True)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard)
    start=time.monotonic();initial=step
    progress=Progress(step,a.steps,start,a.minutes)
    stop,previous=asmr.stop_handler()
    last=time.monotonic()
    out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    def save():
        asmr.save_checkpoint(a.checkpoint,dict(kind="native-multirate-flow-v1",settings=settings,step=step,
            config=config,context=n,codec_hash=digest,mean=mean.cpu(),std=std.cpu(),model=model.state_dict(),
            ema=ema.state_dict(),optimizer=opt.state_dict(),elapsed_seconds=elapsed_before+time.monotonic()-start,
            window_rng=windows.rng.getstate(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    @torch.inference_mode()
    def validate(audio):
        values=[]
        for i,x in enumerate(fixed):
            def calc(reverse):
                rng=torch.Generator(device=a.device).manual_seed(a.seed+100+i)
                with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                    return [float(v) for v in ema.model.loss(x[None],rng,prefix=False,reverse=reverse)]
            ls,lf=calc(False);_,shuffled=calc(True)
            values.append((ls,lf,shuffled))
        scores=torch.tensor(values).mean(0).tolist()
        metrics=dict(step=step,slow_val=scores[0],fast_val=scores[1],reversed_slow_val=scores[2],
                     guide_gain=scores[2]-scores[1],elapsed_seconds=elapsed_before+time.monotonic()-start)
        if audio:
            for i,x in enumerate(fixed[:3]):
                g=ema.model.sample(n,a.preview_steps,a.seed+1000+i,a.device)
                oracle=ema.model.sample(n,a.preview_steps,a.seed+1000+i,a.device,slow_guide=x[:,:ae.base_dim])
                reference=x*std+mean
                base=reference.clone();base[:,ae.base_dim:]=0
                folder=out/f"clip-{i+1:02d}"
                if not (folder/"codec.wav").exists():
                    asmr.write_audio(folder/"codec.wav",asmr.decode_blocks(ae,reference.T.cpu().numpy()))
                    asmr.write_audio(folder/"slow-only.wav",asmr.decode_blocks(ae,base.T.cpu().numpy()))
                for label,z in (("generated",g),("real-slow",oracle)):
                    y=asmr.decode_blocks(ae,(z*std+mean).T.cpu().numpy())
                    asmr.write_audio(folder/f"step-{step}.{label}.wav",y)
                    if i==0:
                        monitor.audio("audio/"+label,y,ae.sr,step)
                        for stream,lo,hi in (("slow",0,ae.base_dim),("fast",ae.base_dim,ae.dim)):
                            monitor.scalars(step,**{f"{label}_{stream}/"+k:v for k,v in temporal_features(z[None,:,lo:hi],ae.sr/ae.hop).items()})
                            monitor.scalars(step,**{f"reference_{stream}/"+k:v for k,v in temporal_features(x[None,:,lo:hi],ae.sr/ae.hop).items()})
        asmr.append_log(a.checkpoint,metrics)
        monitor.scalars(step,**{"validation/"+k:v for k,v in metrics.items() if k!="step"})
        print(metrics,flush=True)
    try:
        last_validated=-1
        while asmr.training_active(a,step,start,stop):
            x=(windows.batch(a.batch).to(a.device)-mean)/std
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                slow,fast=model.loss(x)
                loss=slow+fast
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite flow objective")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();step+=1;ema.update(model,step)
            if step%20==0:monitor.scalars(step,**{"train/slow":float(slow.detach()),"train/fast":float(fast.detach())})
            progress.report(step,a.every,last)
            if step==initial+1 or step%a.every==0 or time.monotonic()-last>=300:
                save();validate(step!=initial+1);last=time.monotonic();last_validated=step
                auto_publish()
        if step>initial:
            save()
            if last_validated!=step or step==initial+1:validate(True)
    finally:
        monitor.close();signal.signal(signal.SIGINT,previous)
    auto_publish(force=True)


@torch.inference_mode()
def generate(a):
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if ck.get("kind")!="native-multirate-flow-v1" or ck["step"]<1 or asmr.file_hash(a.codec)!=ck["codec_hash"]:
        raise ValueError("Wrong checkpoint or frozen codec")
    ae=asmr.load_codec(a.codec,a.device)
    model=NativeFlow(**ck["config"]).to(a.device).eval()
    model.load_state_dict(ck["ema"])
    n=ck["context"];total=math.ceil(a.seconds*ae.sr/ae.hop)
    overlap=max(1,min(n-1,round(a.overlap*ae.sr/ae.hop)))
    x=model.session(n,total,overlap,a.steps,a.seed,a.device)
    z=(x*ck["std"].to(a.device)+ck["mean"].to(a.device)).T.cpu().numpy()
    y=asmr.decode_blocks(ae,z)
    asmr.write_audio(a.output,y[:round(a.seconds*ae.sr)])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.set_defaults(fn=train)
    t.add_argument("cache");t.add_argument("checkpoint");t.add_argument("--codec",required=True)
    t.add_argument("--context",type=asmr.integer,default=512)
    t.add_argument("--slow-width",type=asmr.integer,default=256)
    t.add_argument("--fast-width",type=asmr.integer,default=384)
    t.add_argument("--layers",type=asmr.integer,default=4)
    t.add_argument("--batch",type=asmr.integer,default=2)
    t.add_argument("--lr",type=asmr.positive,default=3e-4)
    t.add_argument("--minutes",type=asmr.positive);t.add_argument("--steps",type=asmr.integer)
    t.add_argument("--every",type=asmr.integer,default=4000)
    t.add_argument("--val-clips",type=asmr.integer,default=8)
    t.add_argument("--preview-steps",type=asmr.integer,default=32)
    t.add_argument("--resume",action="store_true");t.add_argument("--no-tensorboard",action="store_true")
    g=sub.add_parser("generate");g.set_defaults(fn=generate)
    g.add_argument("checkpoint");g.add_argument("output");g.add_argument("--codec",required=True)
    g.add_argument("--seconds",type=asmr.positive,default=10)
    g.add_argument("--overlap",type=asmr.positive,default=4)
    g.add_argument("--steps",type=asmr.integer,default=64)
    for q in (t,g):
        q.add_argument("--device",default="cuda");q.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.command=="train" and (a.context<4 or (a.minutes is None and a.steps is None)):
        p.error("Context >=4 and a training time or step budget required")
    if a.device.startswith("cuda") and not torch.cuda.is_available():p.error("CUDA unavailable")
    a.fn(a)


if __name__=="__main__":main()
