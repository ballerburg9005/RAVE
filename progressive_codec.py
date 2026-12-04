"""Fresh progressive 48 kHz codec: standalone core, frozen-core feature refinement.

No pretrained weights or waveform-noise generator. The enhancement encoder
sees a reconstruction residual, not an independent copy of the input.
The enhancement decoder modifies the shared synthesis features before output,
with an optional independent direct residual waveform path.
"""
import argparse
import math
import signal
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from hq_codec import (HQCodec, HQAudioLoss, DilatedResidual, Upsample, conv,
                      initialize_full_residuals)
from pqmf import PQMF


class FeatureCorrection(nn.Module):
    """Inject chronologically ordered fast codes at an arbitrary synthesis rate.

    Bias-free projections make the all-zero enhancement an exact identity.
    Earlier corrections propagate through all subsequent synthesis blocks.
    No hard spectral split or permanent smoothing filter is used.
    """
    def __init__(self, fast_dim, channels, fast_per_core, rate):
        super().__init__()
        if fast_per_core % rate and rate % fast_per_core:
            raise ValueError("Nonintegral feature/fast rate")
        self.channels, self.fast_per_core, self.rate = channels, fast_per_core, rate
        self.group = max(1, fast_per_core // rate)
        self.expand = max(1, rate // fast_per_core)
        self.map = nn.Conv1d(fast_dim*self.group, 2*channels*self.expand, 1, bias=False)
        nn.init.zeros_(self.map.weight)

    def forward(self, h, fast):
        b,d,n = fast.shape
        if n % self.group:
            raise ValueError("Unaligned fast stream")
        x = fast.reshape(b,d,n//self.group,self.group).permute(0,1,3,2)
        x = x.reshape(b,d*self.group,n//self.group)
        v = self.map(x)
        v = v.reshape(b,2*self.channels,self.expand,v.shape[-1]).permute(0,1,3,2)
        v = v.reshape(b,2*self.channels,-1)
        if v.shape[-1] != h.shape[-1]:
            raise ValueError("Synthesis correction length mismatch")
        scale,shift = v.chunk(2,1)
        return h + h*scale.tanh() + shift


class DirectCorrection(nn.Module):
    """Signed, overlapping waveform correction with a zero-code identity.
    
    Slow conditioning modulates fast-derived features, never creates a
    standalone output. No PQMF synthesis bottleneck, clipping, or noise.
    """
    def __init__(self, slow_dim, fast_dim, factor, stride, width=128):
        super().__init__()
        self.factor=factor
        self.input=nn.Conv1d(fast_dim,width,3,padding=1,bias=False)
        self.guide=nn.Conv1d(slow_dim,width,1)
        self.blocks=nn.ModuleList(nn.Sequential(
            nn.LeakyReLU(.2),nn.Conv1d(width,width,3,padding=d,dilation=d,bias=False),
            nn.LeakyReLU(.2),nn.Conv1d(width,width,1,bias=False)) for d in (1,2,4,8))
        self.wave=nn.ConvTranspose1d(width,2,2*stride,stride=stride,padding=stride//2,bias=False)
        nn.init.zeros_(self.wave.weight)

    def forward(self,slow,fast):
        h=self.input(fast)
        h=h*(1.+self.guide(slow).repeat_interleave(self.factor,dim=-1).tanh())
        for block in self.blocks:h=h+block(h)
        return self.wave(F.leaky_relu(h,.2)).float()


class ProgressiveCodec(HQCodec):
    """Compatible with the existing cache API; deliberately new weights/model.

    The core uses 512-sample frames (93.75 Hz), 64 coordinates by default.
    The optional enhancement uses 64-sample frames (750 Hz), 8 coordinates
    by default. Both retain native-rate stereo waveform synthesis.
    """
    def __init__(self, sr=48000, width=96, dim=64, transient_dim=0,
                 transient_stride=64, architecture="progressive", hybrid=False):
        nn.Module.__init__(self)
        if sr!=48000 or architecture!="progressive" or transient_stride!=64:
            raise ValueError("Progressive codec requires native 48 kHz and stride 64")
        if width<8 or dim<1 or transient_dim<0:
            raise ValueError("Invalid codec geometry")
        if hybrid and transient_dim!=16:raise ValueError("Hybrid requires 16 fast coordinates")
        self.hybrid=hybrid
        self.feature_dim=8 if hybrid else transient_dim
        self.sr,self.base_dim,self.transient_dim=sr,dim,transient_dim
        self.transient_stride=transient_stride
        self.ratios=[4,2,2,2]
        self.hop=16*math.prod(self.ratios)
        self.factor=self.hop//transient_stride
        self.dim=dim+transient_dim*self.factor
        self.fidelity=True
        self.loss_profile="fidelity-v3"
        self.structure_only=True
        self.stochastic_scale=0.
        self.config=dict(architecture=architecture,sr=sr,width=width,dim=dim,
                         transient_dim=transient_dim,transient_stride=transient_stride)
        if hybrid:self.config["hybrid"]=True
        self.pqmf=PQMF()
        dilations=[[1,3,9],[1,3,9],[1,3,9],[1,3]]
        c=width
        layers=[conv(32,c,7,padding=3,bias=False)]
        radius=3;stride=1
        for r,ds in zip(self.ratios,dilations):
            layers.extend(DilatedResidual(c,d) for d in ds)
            layers.extend([nn.LeakyReLU(.2),conv(c,c*2,2*r,stride=r,padding=r//2,bias=False)])
            radius+=(sum(ds)+r)*stride;stride*=r;c*=2
        layers.extend([nn.LeakyReLU(.2),conv(c,dim,3,padding=1)])
        self.encoder=nn.Sequential(*layers)
        self.stem=conv(dim,c,3,padding=1)
        self.stages=nn.ModuleList()
        channels=[c];rates=[1];rate=1
        for r,ds in zip(reversed(self.ratios),reversed(dilations)):
            self.stages.append(nn.Sequential(nn.LeakyReLU(.2),Upsample(c,c//2,r,"transpose"),
                                              *[DilatedResidual(c//2,d) for d in ds]))
            c//=2;rate*=r;channels.append(c);rates.append(rate)
        # Linear signed subband synthesis: no final tanh clipping or
        # amplitude-product bottleneck. All 16 bands in both ears are retained.
        self.wave=conv(c,32,7,padding=3)
        for module in (self.encoder,self.stem,self.stages,self.wave):
            initialize_full_residuals(module)
        with torch.no_grad():
            self.encoder[-1].parametrizations.weight.original0.mul_(.25)
            self.wave.parametrizations.weight.original0.mul_(.05)
        # Conservative cascade margin includes analysis + base synthesis +
        # residual analysis + corrected synthesis, with no context bypass.
        radius+=stride
        core_context=math.ceil((radius*16+self.pqmf.hk.shape[-1]+4*self.hop)/self.hop)
        self.context_frames=core_context*(3 if transient_dim else 2)
        self.valid_margin=self.context_frames*self.hop
        if transient_dim:
            hidden=128
            self.residual_input=nn.Conv1d(2*transient_stride,hidden,3,padding=1)
            self.residual_guide=nn.Conv1d(dim,hidden,1,bias=False)
            self.residual_encoder=nn.Sequential(DilatedResidual(hidden,1),DilatedResidual(hidden,2),
                                                 DilatedResidual(hidden,4),nn.LeakyReLU(.2),
                                                 nn.Conv1d(hidden,transient_dim,1))
            self.fast_mix=nn.Sequential(nn.Conv1d(self.feature_dim,self.feature_dim,3,padding=1,bias=False),
                                        nn.SiLU(),nn.Conv1d(self.feature_dim,self.feature_dim,3,padding=1,bias=False))
            self.corrections=nn.ModuleList(FeatureCorrection(self.feature_dim,c,self.factor,r)
                                           for c,r in zip(channels,rates))
            if hybrid:self.residual_direct=DirectCorrection(dim,transient_dim,self.factor,transient_stride)
            with torch.no_grad():
                self.residual_encoder[-1].weight.mul_(.1)
                self.residual_encoder[-1].bias.zero_()

    def encode_base(self,x):
        if x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]%self.hop:
            raise ValueError("Expected hop-aligned stereo PCM")
        return self.encoder(self.pqmf(x)*32.).float()

    def _synthesize(self,slow,fast=None):
        h=self.stem(slow)
        direct=self.residual_direct(slow,fast) if fast is not None and self.hybrid else None
        if fast is not None:
            fast=fast[:,:self.feature_dim]
            fast=fast+self.fast_mix(fast)
            h=self.corrections[0](h,fast)
        for i,stage in enumerate(self.stages):
            h=stage(h)
            if fast is not None:h=self.corrections[i+1](h,fast)
        y=self.pqmf.inverse(self.wave(F.leaky_relu(h,.2)).float()).float()
        return y if direct is None else y+direct

    def decode_base(self,slow):
        if slow.ndim!=3 or slow.shape[1]!=self.base_dim:
            raise ValueError("Expected core latent geometry")
        return self._synthesize(slow)

    def pack_fast(self,fast):
        b,d,n=fast.shape
        return fast.reshape(b,d,n//self.factor,self.factor).permute(0,3,1,2).reshape(b,-1,n//self.factor)

    def unpack_fast(self,packed):
        b,_,n=packed.shape
        return packed.reshape(b,self.factor,self.transient_dim,n).permute(0,2,3,1).reshape(b,self.transient_dim,n*self.factor)

    def encode_residual(self,residual,slow):
        if not self.transient_dim:raise ValueError("No enhancement encoder")
        b,_,n=residual.shape
        s=self.transient_stride
        x=residual.reshape(b,2,n//s,s).permute(0,1,3,2).reshape(b,2*s,n//s)
        h=self.residual_input(x*8.)+self.residual_guide(slow).repeat_interleave(self.factor,dim=-1)
        return self.residual_encoder(h).float()

    def encode(self,x):
        slow=self.encode_base(x)
        if not self.transient_dim:return slow
        base=self.decode_base(slow)
        fast=self.encode_residual(x-base,slow)
        return torch.cat((slow,self.pack_fast(fast)),1)

    def distribution(self,x):
        # Compatibility only: this deterministic cache stores means. Training
        # uses an explicit fixed-variance noise channel, not a learned VAE.
        z=self.encode(x)
        return z,torch.full_like(z,2*math.log(.08))

    def decode(self,z,offset=0,noise=False,return_slow=False):
        if z.ndim!=3 or z.shape[1]!=self.dim:raise ValueError("Invalid packed latent geometry")
        slow=z[:,:self.base_dim]
        if not self.transient_dim:
            y=self.decode_base(slow)
            return (y,y) if return_slow else y
        y=self._synthesize(slow,self.unpack_fast(z[:,self.base_dim:]))
        return (y,self.decode_base(slow)) if return_slow else y

    def forward(self,x,structure_only=True,return_slow=False):
        z=self.encode(x)
        rate=.5*z.square().mean()
        if return_slow:
            y,base=self.decode(z,return_slow=True)
            return y,rate,base
        return self.decode(z),rate

    def freeze_core(self):
        if not self.transient_dim:raise ValueError("Freeze only after creating enhancement modules")
        for name,p in self.named_parameters():
            p.requires_grad_(name.startswith(("residual_","fast_mix.","corrections.")))
        return self

    def import_core(self,state):
        if not self.transient_dim:raise ValueError("Expected enhancement model")
        missing,unexpected=self.load_state_dict(state,strict=False)
        if unexpected or any(not k.startswith(("residual_","fast_mix.","corrections.")) for k in missing):
            raise ValueError(f"Core state mismatch: {missing}, {unexpected}")
        return self.freeze_core()

    def import_enhancement(self,state):
        """Exact feature-branch migration; keep first eight channels intact."""
        if not self.hybrid:raise ValueError("Expected hybrid codec")
        current=self.state_dict()
        head=("residual_encoder.4.weight","residual_encoder.4.bias")
        # Sequential head index is 4 (three residual blocks + activation).
        for k,v in state.items():
            if k not in current:raise ValueError("Unexpected old key "+k)
            if k in head:
                if current[k].shape[0]!=16 or v.shape[0]!=8:
                    raise ValueError("Expected 8-to-16 enhancement migration")
                current[k][:8].copy_(v)
            else:
                if current[k].shape!=v.shape:raise ValueError("Shape mismatch "+k)
                current[k].copy_(v)
        if any(k not in state and not k.startswith("residual_direct.") for k in current):
            raise ValueError("Missing original enhancement state")
        self.load_state_dict(current)
        return self.freeze_core()


def scheduled_lr(step, peak, horizon, warmup=2000, hold_fraction=.25, floor=.2):
    """Absolute-step schedule: warmup, long peak plateau, smooth decay.
    A nonzero floor allows an extended run without a restart.
    """
    if horizon<=warmup:raise ValueError("Schedule horizon must exceed LR warmup")
    if step<warmup:return peak*max(.01,(step+1)/warmup)
    hold=max(warmup,int(horizon*hold_fraction))
    t=min(1.,max(0.,(step-hold)/max(1,horizon-hold)))
    return peak*(floor+(1-floor)*.5*(1+math.cos(math.pi*t)))


def phase_distance(x,y,lossfn):
    # Per-ear normalization, with the derivative term preserving upper-band
    # timing rather than merely rewarding a matching magnitude spectrum.
    x,y=lossfn.crop(x.float()),lossfn.crop(y.float())
    def relative(u,v):
        return ((u-v).square().mean((1,2))/u.square().mean((1,2)).detach().clamp_min(1e-8)).mean()
    return .5*(relative(x,y)+relative(x.diff(dim=-1),y.diff(dim=-1)))


def perturb(z,scale,generator=None,clean_mix=False,relative=False):
    if not scale:return z
    noise=torch.randn(z.shape,device=z.device,dtype=z.dtype,generator=generator)
    if relative:
        # Scale-equivariant noise: amplitude inflation does not reduce the
        # effective perturbation. No normalization of individual inference
        # latents and no dependence on another recording at inference.
        sigma=z.detach().float().std(dim=(0,2),unbiased=False,keepdim=True).clamp_min(.05)
        noise=noise*sigma
    if clean_mix:
        # Half of examples remain exact; the rest see a continuum up to sigma.
        b=z.shape[0]
        gain=torch.rand((b,1,1),device=z.device,generator=generator)*scale
        gain=gain*(torch.rand((b,1,1),device=z.device,generator=generator)<.5)
        return z+noise*gain
    return z+noise*scale


def train(a):
    import asmr
    from monitor import Monitor
    from progress import Progress
    from training_report import auto_publish
    from evaluation import audio_metrics

    asmr.check_checkpoint(a)
    m,fingerprint=asmr.manifest(a.cache,"pcm-v1")
    if m["sample_rate"]!=48000:raise ValueError("Use the native 48 kHz PCM cache")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    enhance=a.command=="enhance"
    parent=None
    if enhance:
        if Path(a.base).resolve()==Path(a.checkpoint).resolve():
            raise ValueError("Never overwrite the frozen base")
        parent=asmr.file_hash(a.base)
        base_ck=torch.load(a.base,map_location="cpu",weights_only=True)
        if (base_ck.get("kind")!="rave-offline-v1" or
            base_ck["config"].get("architecture")!="progressive" or
            base_ck["config"].get("transient_dim")!=0 or
            base_ck["step"]<1 or base_ck["cache"]!=fingerprint):
            raise ValueError("Requires a trained standalone progressive base on this exact cache")
        if asmr.file_hash(a.base)!=parent:raise ValueError("Base checkpoint changed while loading")
        config=dict(base_ck["config"],transient_dim=a.fast_dim)
        if a.hybrid:config["hybrid"]=True
    else:
        config=dict(architecture="progressive",sr=48000,width=a.width,dim=a.dim,
                    transient_dim=0,transient_stride=64)
    ae=ProgressiveCodec(**config).to(a.device)
    if enhance:
        ae.import_core(base_ck["model"])
        holdout=set(base_ck["holdout"])
        del base_ck
    else:holdout=None
    init_hash=None
    if enhance and a.init_enhancement:
        if not a.hybrid or a.resume:raise ValueError("New hybrid fork requires --hybrid; do not reinitialize on resume")
        if Path(a.init_enhancement).resolve()==Path(a.checkpoint).resolve():raise ValueError("Use separate hybrid output")
        init_hash=asmr.file_hash(a.init_enhancement)
        init=torch.load(a.init_enhancement,map_location="cpu",weights_only=True)
        if (init.get("parent_hash")!=parent or init.get("cache")!=fingerprint or init.get("config",{}).get("transient_dim")!=8 or init["config"].get("hybrid") or set(init["holdout"])!=holdout or asmr.file_hash(a.init_enhancement)!=init_hash):
            raise ValueError("Requires the matching eight-channel enhancement checkpoint")
        ae.import_enhancement(init["model"]);del init
    asmr.geometry(ae.sr,ae.hop,ae.dim)
    n=math.ceil(a.seconds*ae.sr/ae.hop)*ae.hop
    if n<2*ae.valid_margin+ae.sr//4:
        raise ValueError("Crop too short for progressive codec receptive field")
    tr,va=asmr.split_entries(m["entries"],n,a.seed,holdout)
    holdout=sorted({v["source"] for v in va})
    windows=asmr.Windows(a.cache,tr,n,a.seed+1)
    if a.long_run:
        # Half duration-weighted, half recording-balanced. Preserve every
        # original waveform; avoid an extended session dominating training.
        totals={}
        for row,w in zip(tr,windows.weights):totals[row["source"]]=totals.get(row["source"],0)+w
        total=sum(windows.weights)
        windows.weights=[.5*w/total+.5*w/(len(totals)*totals[row["source"]]) for row,w in zip(tr,windows.weights)]
    # Fixed recording-balanced panel, not cherry-picked high-frequency events.
    cohort,_=asmr.history_cohort(a.cache,va,n,a.seed+91)
    fixed=cohort[:min(a.val_clips,len(cohort))].transpose(1,2).contiguous().to(a.device)
    del cohort
    lossfn=HQAudioLoss(ae).to(a.device)
    params=[p for p in ae.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=a.lr)
    settings=dict(stage=a.command,config=config,cache=fingerprint,parent=parent,crop=n,
                  batch=a.batch,seed=a.seed,lr=a.lr,noise=a.latent_noise,
                  rate_weight=a.rate_weight,warmup=a.robust_warmup,val_clips=a.val_clips)
    if enhance and a.hybrid:settings.update(phase_weight=a.phase_weight)
    if a.long_run:
        settings.update(long_run=True,schedule_steps=a.schedule_steps,lr_warmup=a.lr_warmup,
                        phase_weight=a.phase_weight,phase_warmup=20000,relative_noise=True,
                        sampling="half-recording-balanced",lr_floor=.2,lr_hold=.25)
    step=0;elapsed_before=0.
    if a.resume:
        ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        if ck.get("progressive_settings")!=settings or ck.get("holdout")!=holdout:
            raise ValueError("Resume requires identical architecture, source checkpoint, cache and objective")
        ae.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        init_hash=ck.get("init_enhancement_hash")
        step=ck["step"];elapsed_before=ck["elapsed_seconds"]
        windows.rng.setstate(ck["rng"]);torch.set_rng_state(ck["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(ck["cuda_rng"],a.device)
        del ck
    # Verify the frozen portion never changes, including on resume.
    frozen={k:v.detach().cpu().clone() for k,v in ae.state_dict().items()
            if not k.startswith(("residual_","fast_mix.","corrections."))} if enhance else {}
    if enhance:
        source=torch.load(a.base,map_location="cpu",weights_only=True)["model"]
        for k,v in frozen.items():torch.testing.assert_close(v,source[k],rtol=0,atol=0)
        del source
    print(f"Progressive {a.command}: {sum(p.numel() for p in params):,} trainable / "
          f"{sum(p.numel() for p in ae.parameters()):,} total parameters; "
          f"{ae.sr/ae.hop:.2f}Hz core, {ae.dim} packed dimensions; "
          f"{len({r['source'] for r in tr})} train/{len(holdout)} held out",flush=True)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard)
    start=time.monotonic();initial=step;last=start
    progress=Progress(step,a.steps,start,a.minutes)
    stop,previous=asmr.stop_handler()
    out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()

    def save():
        if enhance:
            for k,v in frozen.items():
                if not torch.equal(ae.state_dict()[k].detach().cpu(),v):
                    raise RuntimeError("Frozen core changed: "+k)
        asmr.save_checkpoint(a.checkpoint,dict(kind="rave-offline-v1",config=config,cache=fingerprint,
            holdout=holdout,step=step,model=ae.state_dict(),optimizer=opt.state_dict(),rng=windows.rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None,
            structure_only=True,stochastic_scale=0.,progressive_settings=settings,parent_hash=parent,
            init_enhancement_hash=init_hash,elapsed_seconds=elapsed_before+time.monotonic()-start))

    @torch.inference_mode()
    def validate(preview):
        ae.eval()
        vals=[];base_vals=[];robust_vals=[];rms=[];phase_vals=[]
        rng=torch.Generator(device=a.device).manual_seed(a.seed+1000)
        for i,x in enumerate(fixed):
            x=x[None]
            # Always validate the exact deterministic inference path in FP32.
            slow=ae.encode_base(x);base=ae.decode_base(slow)
            if enhance:
                code=ae.encode_residual(x-base,slow)
                z=torch.cat((slow,ae.pack_fast(code)),1)
                y=ae.decode(z)
                noisy=ae.decode(torch.cat((slow,ae.pack_fast(perturb(code,a.latent_noise,rng,relative=a.long_run))),1))
            else:
                code=slow;y=base
                noisy=ae.decode_base(perturb(slow,a.latent_noise,rng,relative=a.long_run))
            vals.append(float(lossfn(x,y)))
            base_vals.append(float(lossfn(x,base)) if enhance else vals[-1])
            robust_vals.append(float(lossfn(x,noisy)))
            rms.append(float(code.square().mean().sqrt()))
            if a.long_run:phase_vals.append(float(phase_distance(x,y,lossfn)))
            if preview and i<3:
                folder=out/f"clip-{i+1:02d}"
                def audio(v):return lossfn.crop(v)[0].T.cpu().numpy()
                ref=audio(x);rec=audio(y);base_audio=audio(base);rob=audio(noisy)
                if not (folder/"reference.wav").exists():
                    asmr.write_audio(folder/"reference.wav",ref)
                    if enhance:asmr.write_audio(folder/"frozen-base.wav",base_audio)
                asmr.write_audio(folder/f"step-{step}.wav",rec)
                asmr.write_audio(folder/f"step-{step}.perturbed.wav",rob)
                if i==0:
                    monitor.audio_pair("audio/reference",ref,"audio/reconstruction",rec,ae.sr,step)
                    monitor.audio("audio/perturbed",rob,ae.sr,step)
                    metrics=audio_metrics(ref,rec,ae.sr)
                    monitor.scalars(step,**{"fixed_panel_validation/"+k:v for k,v in metrics.items()
                                            if isinstance(v,(int,float)) and math.isfinite(v)})
        report=dict(step=step,val=sum(vals)/len(vals),base_val=sum(base_vals)/len(base_vals),
                    robust_val=sum(robust_vals)/len(robust_vals),latent_rms=sum(rms)/len(rms),
                    elapsed_seconds=elapsed_before+time.monotonic()-start)
        if phase_vals:report["phase_val"]=sum(phase_vals)/len(phase_vals)
        asmr.append_log(a.checkpoint,report)
        monitor.scalars(step,**{"validation/"+k:v for k,v in report.items() if k!="step"})
        print(report,flush=True)

    try:
        last_validated=-1;last_validation=start
        while asmr.training_active(a,step,start,stop):
            ae.train()
            x=windows.batch(a.batch).transpose(1,2).contiguous().to(a.device)
            opt.zero_grad(set_to_none=True)
            scale=a.latent_noise*min(1.,(step+1)/max(1,a.robust_warmup))
            lr=scheduled_lr(step,a.lr,a.schedule_steps,a.lr_warmup) if a.long_run else a.lr
            for group in opt.param_groups:group["lr"]=lr
            # Exact deterministic base used as residual target. The core
            # is frozen in enhancement training; never let it offload.
            if enhance:
                with torch.no_grad():
                    slow=ae.encode_base(x)
                    base=ae.decode_base(slow)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                if enhance:
                    code=ae.encode_residual(x-base,slow)
                    z=torch.cat((slow,ae.pack_fast(perturb(code,scale,clean_mix=True,relative=a.long_run))),1)
                    y=ae.decode(z)
                else:
                    code=ae.encode_base(x)
                    y=ae.decode_base(perturb(code,scale,clean_mix=True,relative=a.long_run))
                recon=lossfn(x,y)
                # Fixed-variance Gaussian channel: energy term is the
                # mean-dependent part of KL to a unit Gaussian. Not a measured
                # entropy rate. No clipping, quantization or audio denoising.
                rate=.5*code.float().square().mean()
                loss=recon+a.rate_weight*rate
                if (a.long_run or (enhance and a.hybrid)) and a.phase_weight:
                    with torch.autocast(device_type=x.device.type,enabled=False):
                        phase=phase_distance(x,y,lossfn)
                    phase_gain=a.phase_weight*(min(1.,(step+1)/20000) if a.long_run else 1.)
                    loss=loss+phase_gain*phase
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite progressive codec loss")
            loss.backward();grad=nn.utils.clip_grad_norm_(params,5.,error_if_nonfinite=True)
            opt.step();step+=1
            if step%20==0:
                monitor.scalars(step,**{"train/loss":float(loss.detach()),"train/recon":float(recon.detach()),
                    "train/latent_rms":float((2*rate.detach()).sqrt()),"train/noise_sigma":scale,
                    "train/gradient_norm":float(grad),"train/lr":lr})
            progress.report(step,a.every,last)
            if a.long_run:
                # Save frequently for recovery, without running the entire
                # held-out audio benchmark every five minutes.
                due=step==initial+1 or step%a.every==0 or time.monotonic()-last_validation>=1800
                if due or time.monotonic()-last>=300:
                    save();last=time.monotonic()
                    if due:
                        validate(step!=initial+1);last_validated=step;last_validation=time.monotonic()
                    auto_publish()
            elif step==initial+1 or step%a.every==0 or time.monotonic()-last>=300:
                save();validate(step!=initial+1);last=time.monotonic();last_validated=step
                auto_publish()
        if step>initial:
            save()
            if last_validated!=step or step==initial+1:validate(True)
    finally:
        monitor.close();signal.signal(signal.SIGINT,previous)
    auto_publish(force=True)


def main():
    import asmr
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    base=sub.add_parser("base")
    base.add_argument("--width",type=asmr.integer,default=96)
    base.add_argument("--dim",type=asmr.integer,default=64)
    enh=sub.add_parser("enhance")
    enh.add_argument("--base",required=True)
    enh.add_argument("--fast-dim",type=asmr.integer,default=8)
    enh.add_argument("--hybrid",action="store_true")
    enh.add_argument("--init-enhancement")

    for q in (base,enh):
        q.add_argument("cache");q.add_argument("checkpoint")
        q.add_argument("--minutes",type=asmr.positive);q.add_argument("--steps",type=asmr.integer)
        q.add_argument("--seconds",type=asmr.positive,default=6.)
        q.add_argument("--batch",type=asmr.integer,default=2)
        q.add_argument("--every",type=asmr.integer,default=2000)
        q.add_argument("--lr",type=asmr.positive,default=1e-4)
        q.add_argument("--long-run",action="store_true",help="Scheduled LR, relative latent noise, phase loss and recording-balanced sampling")
        q.add_argument("--schedule-steps",type=asmr.integer,default=500000)
        q.add_argument("--lr-warmup",type=asmr.integer,default=2000)
        q.add_argument("--phase-weight",type=float,default=1.)
        q.add_argument("--latent-noise",type=float,default=.08)
        q.add_argument("--rate-weight",type=float,default=.002)
        q.add_argument("--robust-warmup",type=asmr.integer,default=10000)
        q.add_argument("--val-clips",type=asmr.integer,default=8)
        q.add_argument("--seed",type=int,default=42);q.add_argument("--device",default="cuda")
        q.add_argument("--resume",action="store_true");q.add_argument("--no-tensorboard",action="store_true")
    a=p.parse_args()
    if a.minutes is None and a.steps is None:p.error("Set a time or step budget")
    if any(not math.isfinite(v) or v<0 for v in (a.latent_noise,a.rate_weight)):
        p.error("Latent noise and rate weight must be finite nonnegative")
    if not math.isfinite(a.phase_weight) or a.phase_weight<0:p.error("Phase weight must be finite nonnegative")
    if a.long_run and a.schedule_steps<=a.lr_warmup:p.error("Schedule horizon must exceed warmup")
    if a.device.startswith("cuda") and not torch.cuda.is_available():p.error("CUDA unavailable")
    train(a)


if __name__=="__main__":main()
