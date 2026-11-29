"""Predictive nonlinear event tokenizer; trained independently of the waveform codec.

Fixed ordered acoustic targets prevent collapse. The local tokenizer does
not see future blocks; a causal context network predicts their identity
at multiple distances. A nonlinear guide reconstructs the ordered block.
"""
import argparse
import math
import signal
import time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
import asmr
from autoregressive_prior import CausalBlock,ContiguousWindows,frozen
from monitor import Monitor
from prior_utils import EMA
from progress import Progress


class GestureTokenizer(nn.Module):
    def __init__(self,block,dim,rank,width=512,layers=4,horizons=(1,2,4,8,16,32)):
        super().__init__()
        self.block=block;self.dim=dim;self.rank=rank;self.width=width
        self.horizons=tuple(horizons)
        if block%4 or width%64:raise ValueError("Invalid gesture geometry")
        self.local=nn.Sequential(nn.Linear(dim*4,width),nn.LayerNorm(width),nn.SiLU(),
                                 nn.Linear(width,width),nn.SiLU())
        self.pool=nn.Sequential(nn.Linear(block//4*width,width),nn.LayerNorm(width),nn.SiLU(),
                                nn.Linear(width,rank))
        self.guide_net=nn.Sequential(nn.Linear(rank,width),nn.LayerNorm(width),nn.SiLU(),
                                     nn.Linear(width,2*width),nn.SiLU(),nn.Linear(2*width,block*dim))
        self.context_in=nn.Linear(rank,width)
        self.context=nn.ModuleList(CausalBlock(width) for _ in range(layers))
        self.context_norm=nn.RMSNorm(width)
        self.predict=nn.ModuleList(nn.Linear(width,rank) for _ in self.horizons)
        # Fixed targets: no online target encoder can collapse to a constant.
        self.register_buffer("target_basis",torch.zeros(block*dim,rank))
        self.register_buffer("target_center",torch.zeros(block*dim))
        self.register_buffer("target_scale",torch.ones(rank))

    def encode(self,x):
        b,n,d=x.shape
        if n%self.block or d!=self.dim:raise ValueError("Unaligned gesture input")
        local=self.local(x.reshape(b,n//self.block,self.block//4,4*d))
        return self.pool(local.flatten(-2))

    def guide(self,c):
        return self.guide_net(c).reshape(c.shape[0],-1,self.dim)

    def targets(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            u=x.float().reshape(x.shape[0],-1,self.block*self.dim)
            return ((u-self.target_center)@self.target_basis)/self.target_scale

    def losses(self,x):
        c=self.encode(x);guide=self.guide(c)
        target=self.targets(x).detach()
        recon=F.smooth_l1_loss(guide.float(),x.float(),beta=.5)
        # Retain ordered within-block motion, not only mean activity.
        motion=F.smooth_l1_loss(guide.float().diff(dim=1),x.float().diff(dim=1),beta=.5)
        h=self.context_in(c)
        for layer in self.context:h=layer(h)
        h=self.context_norm(h)
        terms=[];retrieval=[]
        for horizon,head in zip(self.horizons,self.predict):
            if horizon>=c.shape[1]:continue
            pred=head(h[:,:-horizon]).float()
            truth=target[:,horizon:].float()
            # Contrastive retrieval against other positions in the SAME
            # recording window: source identity alone cannot solve this.
            q=F.normalize(pred,dim=-1);k=F.normalize(truth,dim=-1)
            logits=q@k.transpose(1,2)/.12
            n=pred.shape[1]
            labels=torch.arange(n,device=x.device)[None,:].expand(x.shape[0],-1)
            ce=F.cross_entropy(logits.flatten(0,1),labels.flatten())
            reg=F.smooth_l1_loss(pred,truth,beta=.5)
            terms.append(reg+.25*ce)
            retrieval.append((logits.argmax(-1)==labels).float().mean())
        future=torch.stack(terms).mean() if terms else recon.new_zeros(())
        acc=torch.stack(retrieval).mean() if retrieval else recon.new_zeros(())
        # Discourage a few high-variance coordinates carrying all information.
        var=c.float().flatten(0,1).std(0,unbiased=False)
        spread=F.relu(.5-var).mean()
        return dict(recon=recon,motion=motion,future=future,retrieval=acc,spread=spread)

    def objective(self,x,predict_weight):
        v=self.losses(x)
        return v["recon"]+.5*v["motion"]+predict_weight*v["future"]+.1*v["spread"],v


def train(a):
    asmr.check_checkpoint(a)
    m,fingerprint=asmr.read_cache(a.cache)
    h,ck,digest=frozen(a.hierarchy,a.device)
    if ck["cache"]!=fingerprint or ck["codec_hash"]!=asmr.file_hash(a.codec):
        raise ValueError("Wrong hierarchy, latent cache or codec")
    torch.manual_seed(a.seed);torch.set_float32_matmul_precision("high")
    event_seconds=h.block*asmr.HOP/asmr.SR
    n=max(8,math.ceil(a.seconds/event_seconds))
    horizons=sorted({max(1,round(s/event_seconds)) for s in (1,3,6,10,20,30,60) if round(s/event_seconds)<n-2})
    cfg=dict(block=h.block,dim=h.dim,rank=h.rank,width=a.width,layers=a.layers,horizons=horizons)
    hold=set(m["holdout"])
    tr=ContiguousWindows(a.cache,[r for r in m["entries"] if r["source"] not in hold],n*h.block,a.seed+1,asmr.HOP)
    va=ContiguousWindows(a.cache,[r for r in m["entries"] if r["source"] in hold],n*h.block,a.seed+2,asmr.HOP)
    mean=ck["mean"].to(a.device);std=ck["std"].to(a.device)
    fixed=(va.cohort().to(a.device)-mean)/std
    model=GestureTokenizer(**cfg).to(a.device)
    with torch.no_grad():
        model.target_basis.copy_(h.basis);model.target_center.copy_(h.center);model.target_scale.copy_(h.scale)
    del h
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    settings=dict(config=cfg,cache=fingerprint,hierarchy_hash=digest,codec_hash=m["codec_hash"],batch=a.batch,seed=a.seed,lr=a.lr,predict_weight=a.predict_weight,context=n)
    step=0
    if a.resume:
        old=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if old.get("kind")!="gesture-tokenizer-v1" or old["settings"]!=settings:raise ValueError("Resume settings differ")
        model.load_state_dict(old["model"]);opt.load_state_dict(old["optimizer"])
        step=old["step"];tr.rng.setstate(old["window_rng"]);torch.set_rng_state(old["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(old["cuda_rng"],a.device)
    ema=EMA(model)
    if a.resume:ema.load_state_dict(old["ema"]);del old
    ae=asmr.load_codec(a.codec,a.device)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard)
    start=time.monotonic();initial=step;last=start
    stop,previous=asmr.stop_handler()
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    progress=Progress(step,a.steps,start,a.minutes,10)
    print(f"Predictive gestures: {n*event_seconds:.2f}s context, {event_seconds:.3f}s event, {sum(p.numel() for p in model.parameters()):,} parameters; horizons {[round(v*event_seconds,2) for v in horizons]}s",flush=True)
    def save():
        asmr.save_checkpoint(a.checkpoint,dict(kind="gesture-tokenizer-v1",settings=settings,step=step,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
            mean=mean.cpu(),std=std.cpu(),sample_rate=asmr.SR,hop=asmr.HOP,dim=asmr.DIM,
            window_rng=tr.rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    @torch.no_grad()
    def preview():
        obj,v=ema.model.objective(fixed,a.predict_weight)
        monitor.scalars(step,**{"validation/"+k:float(y) for k,y in v.items()})
        asmr.append_log(a.checkpoint,dict(step=step,val=float(obj),elapsed_seconds=time.monotonic()-start))
        print(f"step={step} held-out guide={float(v['recon']):.5f} future={float(v['future']):.5f} retrieval={float(v['retrieval']):.3f}",flush=True)
        # Same held-out ordered latents, original codec vs nonlinear guide.
        x=fixed[:1,:min(n,max(1,round(30/event_seconds)))*cfg["block"]]
        y=ema.model.guide(ema.model.encode(x))
        def dec(z):return asmr.decode_blocks(ae,(z[0]*std+mean).T.cpu().numpy())
        ref,rec=dec(x),dec(y)
        out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
        asmr.write_audio(out/f"step-{step}.reference.wav",ref);asmr.write_audio(out/f"step-{step}.wav",rec)
        monitor.audio_pair("audio/reference",ref,"audio/reconstruction",rec,asmr.SR,step)
    try:
        while asmr.training_active(a,step,start,stop):
            x=(tr.batch(a.batch).to(a.device)-mean)/std
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                obj,terms=model.objective(x,a.predict_weight)
            if not torch.isfinite(obj):raise RuntimeError("Nonfinite tokenizer objective")
            obj.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
            step+=1;ema.update(model,step)
            if step%20==0:monitor.scalars(step,**{"train/"+k:v.detach().item() for k,v in terms.items()})
            progress.report(step,a.every,last)
            if step==initial+1 or step%a.every==0 or time.monotonic()-last>=300:
                save();preview();last=time.monotonic()
        if step>initial:save()
    finally:
        monitor.close();signal.signal(signal.SIGINT,previous)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("checkpoint");p.add_argument("--hierarchy",required=True);p.add_argument("--codec",required=True)
    p.add_argument("--seconds",type=asmr.positive,default=120);p.add_argument("--width",type=asmr.integer,default=512)
    p.add_argument("--layers",type=asmr.integer,default=4);p.add_argument("--batch",type=asmr.integer,default=8)
    p.add_argument("--lr",type=asmr.positive,default=3e-4);p.add_argument("--predict-weight",type=asmr.positive,default=.5)
    p.add_argument("--steps",type=asmr.integer);p.add_argument("--minutes",type=asmr.positive)
    p.add_argument("--every",type=asmr.integer,default=2000);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda");p.add_argument("--resume",action="store_true");p.add_argument("--no-tensorboard",action="store_true")
    train(p.parse_args())


if __name__=="__main__":main()
