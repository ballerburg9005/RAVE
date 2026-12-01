"""Experimental coarse-to-fine latent flow. No pretrained or text models.
A train-only PCA of ordered ~1.4s blocks is a deliberately simple learned
scaffold, NOT a semantic tokenizer. The second flow generates the orthogonal
detail residual conditioned on that scaffold. Baseline checkpoints untouched.
"""
import argparse
import math
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import asmr
from flow_transformer import FlowTransformer, timestep_embedding
from prior_utils import EMA, temporal_features
from monitor import Monitor


class DetailFlow(FlowTransformer):
    def __init__(self, width, layers, dim, patch=4):
        super().__init__(width, layers, dim, patch, conditional=True)
        self.scaffold = nn.Linear(dim*patch, width)

    def forward(self, x, t, known, guide):
        b,n,d=x.shape
        h=self.input(x.reshape(b,n//self.patch,d*self.patch))
        h=h+self.scaffold(guide.reshape(b,n//self.patch,d*self.patch))
        h=h+self.mask_embedding(known.float().reshape(b,n//self.patch,self.patch).mean(-1,keepdim=True))
        c=self.time(timestep_embedding(t,self.width))
        for block in self.blocks:
            h=block(h,c)
        shift,scale=self.final_mod(c).chunk(2,-1)
        return self.output(self.final_norm(h)*(1+scale[:,None])+shift[:,None]).reshape(b,n,d)


class Hierarchy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.block=config["block"]
        self.dim=config["dim"]
        self.rank=config["rank"]
        self.coarse=FlowTransformer(config["width"],config["layers"],self.rank,1,True)
        self.detail=DetailFlow(config.get("detail_width",config["width"]),config["layers"],self.dim,patch=config.get("detail_patch",4))
        self.register_buffer("center",torch.zeros(self.block*self.dim))
        self.register_buffer("basis",torch.zeros(self.block*self.dim,self.rank))
        self.register_buffer("scale",torch.ones(self.rank))

    def flatten(self,x):
        return x.reshape(x.shape[0],-1,self.block*self.dim)

    def project(self,r):
        # Numerical projection in FP32 even when transformer runs in BF16.
        with torch.autocast(device_type=r.device.type,enabled=False):
            u=self.flatten(r.float())
            return (u-(u@self.basis)@self.basis.T).reshape_as(r)

    def split(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            u=self.flatten(x.float())-self.center
            c=(u@self.basis)/self.scale
            g=self.guide(c)
            return c,self.project(x-g)

    def guide(self,c):
        with torch.autocast(device_type=c.device.type,enabled=False):
            return ((c.float()*self.scale)@self.basis.T+self.center).reshape(c.shape[0],-1,self.dim)

    @torch.no_grad()
    def fit_basis(self,windows,mean,std,seed):
        x=torch.cat([windows.batch(4) for _ in range(32)],0)
        x=(x.to(mean.device)-mean)/std
        u=self.flatten(x).reshape(-1,self.block*self.dim)
        # Bound fit cost; only training recordings are sampled.
        g=torch.Generator(device=u.device).manual_seed(seed)
        if len(u)>4096:u=u[torch.randperm(len(u),device=u.device,generator=g)[:4096]]
        if self.rank>=min(u.shape):raise ValueError("Insufficient PCA examples for rank")
        self.center.copy_(u.mean(0))
        u=u-self.center
        _,s,v=torch.pca_lowrank(u,q=min(self.rank+8,min(u.shape)),center=False,niter=3)
        self.basis.copy_(v[:,:self.rank])
        self.scale.copy_((s[:self.rank]/math.sqrt(len(u)-1)).clamp_min(.001))
        return float(s[:self.rank].square().sum()/u.square().sum().clamp_min(1e-8))

    def loss(self,x,generator=None,shuffle_guide=False):
        c,r=self.split(x)
        b,m,_=c.shape
        device=x.device
        lengths=torch.randint(max(1,m//4),max(2,3*m//4+1),(b,),device=device,generator=generator).clamp(max=m-1)
        lengths=lengths*(torch.rand(b,device=device,generator=generator)<.5)
        known=torch.arange(m,device=device)[None,:]<lengths[:,None]
        def mix(clean,noise,t,mask):
            return torch.where(mask[...,None],clean,clean*(1-t[:,None,None])+noise*t[:,None,None])
        def error(pred,target,mask):
            return ((pred.float()-target).square()*(~mask[...,None])).sum()/((~mask).sum()*target.shape[-1]).clamp_min(1)
        t=torch.rand(b,device=device,generator=generator)
        nc=torch.randn(c.shape,device=device,generator=generator)
        lc=error(self.coarse(mix(c,nc,t,known),t,known),nc-c,known)
        t=torch.rand(b,device=device,generator=generator)
        nr=self.project(torch.randn(r.shape,device=device,generator=generator))
        mask=known.repeat_interleave(self.block,dim=1)
        guide=c
        if shuffle_guide:
            # Disrupt the unknown scaffold only; keep identical noise and history.
            shuffled=[]
            for i in range(b):
                p=int(lengths[i])
                shuffled.append(torch.cat((c[i,:p],c[i,p:].flip(0)),0))
            guide=torch.stack(shuffled)
        lr=error(self.project(self.detail(mix(r,nr,t,mask),t,mask,self.guide(guide))),nr-r,mask)
        return lc,lr

    @torch.inference_mode()
    def sample(self,frames,steps,seed,device,prefix=None):
        m=frames//self.block
        p=0 if prefix is None else prefix.shape[0]//self.block
        if prefix is not None and (prefix.shape[0]%self.block or not 0<p<m):raise ValueError("Bad block-aligned prefix")
        pc,pr=(None,None) if prefix is None else self.split(prefix[None])
        c=asmr.sample(self.coarse,m,steps,seed,device,None if pc is None else pc[0],solver="heun")[None]
        guide=self.guide(c)
        g=torch.Generator(device=device).manual_seed(seed+1000003)
        x=self.project(torch.randn((1,frames,self.dim),device=device,generator=g))
        mask=(torch.arange(frames,device=device)[None,:]<p*self.block)
        def keep(v):
            return v if pr is None else torch.cat((pr,v[:,p*self.block:]),dim=1)
        x=keep(x)
        def vel(v,t):
            return self.project(self.detail(v,torch.full((1,),t,device=device),mask,guide))
        for i in range(steps,0,-1):
            v=vel(x,i/steps)
            proposal=keep(x-v/steps)
            x=keep(x-(v+vel(proposal,(i-1)/steps))/(2*steps))
        y=(guide+self.project(x))[0]
        return y if prefix is None else torch.cat((prefix,y[p*self.block:]),0)

    @torch.inference_mode()
    def session(self,context,total,overlap,steps,seed,device):
        first=self.sample(context,steps,seed,device)
        parts=[first];length=context;prev=first;i=1
        while length<total:
            prev=self.sample(context,steps,seed+i,device,prev[-overlap:])
            fresh=prev[overlap:];parts.append(fresh);length+=len(fresh);i+=1
        return torch.cat(parts,0)[:total]


def train(a):
    from training_report import auto_publish
    asmr.check_checkpoint(a)
    m,fingerprint=asmr.read_cache(a.cache)
    if asmr.file_hash(a.codec)!=m["codec_hash"]:raise ValueError("Wrong frozen codec")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    block=max(4,round(a.event_seconds*asmr.SR/asmr.HOP/4)*4)
    n=math.ceil(asmr.frames(a.seconds)/block)*block
    if n//block<4:raise ValueError("Need at least four event blocks")
    config=dict(block=block,dim=asmr.DIM,rank=a.rank,width=a.width,layers=a.layers)
    # A linear velocity head narrower than its output leaves a fixed
    # subspace of the initial noise invariant under the flow.
    if a.resume:
        previous_config=torch.load(a.checkpoint,map_location="cpu",weights_only=True)["config"]
        detail_patch=a.detail_patch if a.detail_patch is not None else previous_config.get("detail_patch",4)
        detail_width=a.detail_width if a.detail_width is not None else previous_config.get("detail_width",a.width)
    else:
        detail_patch=a.detail_patch if a.detail_patch is not None else (4 if asmr.DIM*4<=a.width else 1)
        detail_width=a.detail_width if a.detail_width is not None else max(a.width,math.ceil(asmr.DIM*detail_patch/64)*64)
    if block%detail_patch:raise ValueError("Event block must align with detail patch")
    if detail_width<asmr.DIM*detail_patch:
        raise ValueError("Rank-limited detail velocity: use a fresh run with --detail-patch 1 and --detail-width >= latent dimension")
    if detail_patch!=4 or detail_width!=a.width:
        config.update(detail_patch=detail_patch,detail_width=detail_width)
    print(f"Detail flow: patch {detail_patch}, input/output {asmr.DIM*detail_patch}, width {detail_width}",flush=True)
    tr,va=asmr.split_entries(m["entries"],n,a.seed,set(m["holdout"]))
    mean,std=[x.to(a.device) for x in asmr.stats(a.cache,tr)]
    train_set=asmr.Windows(a.cache,tr,n,a.seed+1)
    fixed,_=asmr.history_cohort(a.cache,va,n,a.seed+2)
    fixed=(fixed.to(a.device)-mean)/std
    model=Hierarchy(config).to(a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=a.lr)
    step=0
    if a.resume:
        ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
        if (ck["config"],ck["frames"],ck["cache"],ck["batch"],ck["seed"])!=(config,n,fingerprint,a.batch,a.seed):raise ValueError("Resume requires identical config, cache, batch and seed")
        model.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        step=ck["step"];train_set.rng.setstate(ck["window_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
        explained=ck["explained"]
    else:
        explained=model.fit_basis(asmr.Windows(a.cache,tr,n,a.seed+3),mean,std,a.seed)
    ema=EMA(model)
    if a.resume:ema.load_state_dict(ck["ema"]);del ck
    ae=asmr.load_codec(a.codec,a.device)
    print(f"Hierarchy: {n*asmr.HOP/asmr.SR:.2f}s, block {block*asmr.HOP/asmr.SR:.3f}s, {n//block} event tokens, PCA training energy fraction {explained:.3f}; {sum(p.numel() for p in model.parameters()):,} parameters",flush=True)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard)
    start=time.monotonic()
    stop,previous=asmr.stop_handler()
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    def save():
        asmr.save_checkpoint(a.checkpoint,dict(kind="hierarchy-v1",config=config,frames=n,cache=fingerprint,codec_hash=m["codec_hash"],sample_rate=asmr.SR,hop=asmr.HOP,dim=asmr.DIM,
            batch=a.batch,seed=a.seed,step=step,mean=mean.cpu(),std=std.cpu(),explained=explained,model=model.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
            window_rng=train_set.rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    def preview():
        with torch.no_grad():
            def evaluate(shuffle):
                g=torch.Generator(device=a.device).manual_seed(a.seed+4)
                return [float(x) for x in ema.model.loss(fixed,g,shuffle)]
            vc,vd=evaluate(False);_,vs=evaluate(True)
            xgen=ema.model.sample(n,a.preview_steps,a.seed+5,a.device)
            z=(xgen*std+mean).T.cpu().numpy()
            y=asmr.decode_blocks(ae,z)
            out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
            asmr.write_audio(out/f"step-{step}.wav",y)
            monitor.audio("audio/generated",y,asmr.SR,step)
            metrics=dict(step=step,coarse_val=vc,detail_val=vd,shuffled_guide_val=vs,guide_gain=vs-vd)
            asmr.append_log(a.checkpoint,metrics)
            monitor.scalars(step,**{"validation/"+k:v for k,v in metrics.items() if k!="step"})
            monitor.scalars(step,**{"generated_latents/"+k:v for k,v in temporal_features(xgen[None],asmr.SR/asmr.HOP).items()})
            monitor.scalars(step,**{"reference_latents/"+k:v for k,v in temporal_features(fixed,asmr.SR/asmr.HOP).items()})
            print(f"step={step} coarse_val={vc:.5f} detail_val={vd:.5f} correct-scaffold gain={vs-vd:+.5f}",flush=True)
    last=time.monotonic();initial=step
    try:
        while asmr.training_active(a,step,start,stop):
            x=(train_set.batch(a.batch).to(a.device)-mean)/std
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                c,r=model.loss(x)
                loss=c+r
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite flow loss")
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True);opt.step()
            step+=1;ema.update(model,step)
            if step%20==0:monitor.scalars(step,**{"train/coarse":c.detach().item(),"train/detail":r.detach().item()})
            if step==initial+1 or step%a.every==0 or time.monotonic()-last>=300:
                save();preview();last=time.monotonic()
                auto_publish()
        if step>initial:
            save()
            if step!=initial+1 and step%a.every!=0:preview()
    finally:
        monitor.close();signal.signal(signal.SIGINT,previous)
    auto_publish(force=True)


@torch.inference_mode()
def generate(a):
    ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    if ck.get("kind")!="hierarchy-v1" or ck["step"]<1:raise ValueError("Expected trained hierarchy checkpoint")
    if asmr.file_hash(a.codec)!=ck["codec_hash"]:raise ValueError("Wrong frozen codec")
    asmr.geometry(ck["sample_rate"],ck["hop"],ck["dim"])
    model=Hierarchy(ck["config"]).to(a.device).eval()
    model.load_state_dict(ck["ema"])
    n=ck["frames"];block=model.block
    total=asmr.frames(a.seconds) if a.seconds else n
    overlap=max(block,min(n-block,round(a.overlap*asmr.SR/asmr.HOP/block)*block))
    x=model.session(n,total,overlap,a.steps,a.seed,a.device)
    z=(x*ck["std"]+ck["mean"]).T.cpu().numpy()
    if not np.isfinite(z).all():raise RuntimeError("Nonfinite generation")
    ae=asmr.load_codec(a.codec,a.device)
    y=asmr.decode_blocks(ae,z)
    if a.seconds:y=y[:round(a.seconds*asmr.SR)]
    p=Path(a.output);asmr.write_audio(p,y)
    np.save(p.with_suffix(".latents.npy"),z)
    asmr.atomic_json(p.with_suffix(".json"),dict(codec="rave-offline-v1",codec_hash=ck["codec_hash"],hop=asmr.HOP,sample_rate=asmr.SR,seconds=len(y)/asmr.SR,
        seed=a.seed,sampling_steps=a.steps,solver="heun",checkpoint=str(Path(a.checkpoint).resolve()),checkpoint_step=ck["step"],latent_file=p.with_suffix(".latents.npy").name,
        hierarchy=ck["config"],context_frames=n,continuation_overlap_frames=overlap if total>n else 0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    t=sub.add_parser("train");t.set_defaults(fn=train)
    t.add_argument("cache");t.add_argument("checkpoint");t.add_argument("--codec",required=True)
    t.add_argument("--seconds",type=asmr.positive,default=60)
    t.add_argument("--event-seconds",type=asmr.positive,default=1.36)
    t.add_argument("--rank",type=asmr.integer,default=64)
    t.add_argument("--width",type=asmr.integer,default=256)
    t.add_argument("--detail-width",type=asmr.integer,help="Independent detail transformer width, at least patch * latent dim")
    t.add_argument("--detail-patch",type=int,choices=[1,2,4],help="Detail patch length; auto selects a full-rank geometry for wide latents")
    t.add_argument("--layers",type=asmr.integer,default=8)
    t.add_argument("--batch",type=asmr.integer,default=4)
    t.add_argument("--lr",type=asmr.positive,default=3e-4)
    t.add_argument("--steps",type=asmr.integer);t.add_argument("--minutes",type=asmr.positive)
    t.add_argument("--every",type=asmr.integer,default=1000)
    t.add_argument("--preview-steps",type=asmr.integer,default=32)
    t.add_argument("--resume",action="store_true");t.add_argument("--no-tensorboard",action="store_true")
    g=sub.add_parser("generate");g.set_defaults(fn=generate)
    g.add_argument("checkpoint");g.add_argument("output");g.add_argument("--codec",required=True)
    g.add_argument("--seconds",type=asmr.positive);g.add_argument("--overlap",type=asmr.positive,default=20)
    g.add_argument("--steps",type=asmr.integer,default=64)
    for q in (t,g):
        q.add_argument("--device",default="cuda");q.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if a.device.startswith("cuda") and not torch.cuda.is_available():p.error("CUDA unavailable")
    a.fn(a)

if __name__=="__main__":main()
