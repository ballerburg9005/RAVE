"""Experimental RAVE-style frozen-encoder adversarial decoder refinement.
Compact joint-stereo waveform critics; no pretrained models or new latent geometry.
"""
import torch
from torch import nn
from torch.nn import functional as F

class WaveCritic(nn.Module):
    def __init__(self,width=16,fidelity=False):
        super().__init__()
        self.layers=nn.ModuleList()
        c=2
        for i in range(4):
            out=width*2**i
            layer=nn.Conv1d(c,out,15 if fidelity or i==0 else 9,stride=4 if fidelity or i else 2,padding=7 if fidelity or i==0 else 4)
            self.layers.append(nn.utils.parametrizations.weight_norm(layer) if fidelity else layer)
            c=out
        self.score=nn.Conv1d(c,1,3,padding=1)
    def forward(self,x):
        features=[]
        for layer in self.layers:
            x=F.leaky_relu(layer(x),.2)
            features.append(x)
        return self.score(x),features

class MultiScaleCritic(nn.Module):
    def __init__(self,width=16,scales=3,fidelity=False):
        super().__init__()
        self.critics=nn.ModuleList([WaveCritic(width,fidelity) for _ in range(scales)])
    def forward(self,x):
        outputs=[]
        for i,critic in enumerate(self.critics):
            if i: x=F.avg_pool1d(x,4,stride=2,padding=1,count_include_pad=False)
            outputs.append(critic(x))
        return outputs

def discriminator_loss(real,fake):
    return sum(F.relu(1-r).mean()+F.relu(1+f).mean() for (r,_),(f,_) in zip(real,fake))/len(real)

def generator_losses(real,fake,relative=False,fidelity=False):
    adv=-sum(f.mean() for f,_ in fake)/len(fake)
    def distance(r,f):
        r=r.detach()
        if fidelity:
            axes=tuple(range(1,r.ndim))
            return ((r-f).abs().mean(axes)/(r.abs().mean(axes)+1e-6)).mean()
        return (r-f).abs().mean()/(r.abs().mean()+1e-3) if relative else (r-f).abs().mean()
    fm=sum(sum(distance(r,f) for r,f in zip(rs,fs))/len(rs)
           for (_,rs),(_,fs) in zip(real,fake))/len(real)
    return adv,fm

def refine_update(ae,critic,x,opt_g,opt_d,lossfn,adv_weight,fm_weight,update_generator=True,update_discriminator=True,decode_noise=None,phase_weight=0.,grid_weight=0.,latent_noise=0.,relative_noise=False):
    # Use the exact representation cached by prepare (posterior mean).
    ae.eval()
    with torch.no_grad(): z=ae.encode(x)
    if latent_noise:
        from progressive_codec import perturb
        z=perturb(z,latent_noise,clean_mix=True,relative=relative_noise)
    hq=isinstance(critic,HQCritic)
    crop=lossfn.crop if hq else lambda v:v
    target=crop(x)
    def decode():
        return ae.decode(z) if decode_noise is None else ae.decode(z,noise=decode_noise)
    if hasattr(ae,"decoder"):ae.decoder.train()
    dloss=None
    if update_discriminator:
        critic.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad(): fake=crop(decode())
        dloss=discriminator_loss(critic(target),critic(fake))
        if not torch.isfinite(dloss): raise RuntimeError("Nonfinite discriminator loss")
        dloss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),5,error_if_nonfinite=True)
        opt_d.step()
    if not update_generator: return dict(discriminator=dloss.item())
    critic.requires_grad_(False)
    opt_g.zero_grad(set_to_none=True)
    if hasattr(ae,"decoder"):ae.decoder.train()
    try:
        if grid_weight:
            y,slow=ae.decode(z,noise=False,return_slow=True)
        else:y=decode()
        with torch.no_grad(): real=critic(target)
        adv,fm=generator_losses(real,critic(crop(y)),relative=hq,fidelity=getattr(critic,"fidelity",False))
        recon=lossfn(x,y)
        loss=recon+adv_weight*adv+fm_weight*fm
        phase=grid_slow=grid_full=recon.new_zeros(())
        if phase_weight:
            def relative_mse(u,v):
                u,v=u.float(),v.float()
                power=u.square().mean((1,2)).detach().clamp_min(1e-8)
                return ((u-v).square().mean((1,2))/power).mean()
            pred=crop(y)
            phase=.5*(relative_mse(target,pred)+relative_mse(target.diff(dim=-1),pred.diff(dim=-1)))
            loss=loss+phase_weight*phase
        if grid_weight:
            import math
            from grid_loss import excess_grid_loss
            periods=sorted(set([16,ae.transient_stride,ae.hop]+[16*math.prod(ae.ratios[:k]) for k in range(1,len(ae.ratios)+1)]))
            grid_slow=excess_grid_loss(target,crop(slow),periods)
            grid_full=excess_grid_loss(target,crop(y),periods)
            loss=loss+.5*grid_weight*(grid_slow+grid_full)
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite refinement loss")
        loss.backward()
        nn.utils.clip_grad_norm_([p for group in opt_g.param_groups for p in group["params"]],5,error_if_nonfinite=True)
        opt_g.step()
    finally: critic.requires_grad_(True)
    result=dict(loss=loss.item(),recon=recon.item(),adversarial=adv.item(),feature_matching=fm.item())
    if phase_weight:result["phase_error"]=phase.item()
    if grid_weight:result.update(grid_slow=grid_slow.item(),grid_full=grid_full.item())
    if dloss is not None:result["discriminator"]=dloss.item()
    return result


class PeriodCritic(nn.Module):
    """RAVE/HiFi-GAN period discriminator, jointly processing stereo."""
    def __init__(self,width,period,fidelity=False):
        super().__init__()
        self.period=period
        layers=[];c=2
        for i in range(4):
            d=width*2**i if fidelity else min(width*2**i,256)
            layers.append(nn.utils.parametrizations.weight_norm(nn.Conv2d(c,d,(5,1),stride=(3,1),padding=(2,0))))
            c=d
        self.layers=nn.ModuleList(layers)
        self.score=nn.Conv2d(c,1,(3,1),padding=(1,0))
    def forward(self,x):
        extra=(-x.shape[-1])%self.period
        if extra:x=F.pad(x,(0,extra),mode="reflect" if x.shape[-1]>extra else "replicate")
        x=x.reshape(x.shape[0],2,-1,self.period)
        features=[]
        for layer in self.layers:
            x=F.leaky_relu(layer(x),.2);features.append(x)
        return self.score(x),features

class SpectrumCritic(nn.Module):
    """Complex STFT discriminator; this is a critic, NOT a vocoder."""
    def __init__(self,width,fft,fidelity=False):
        super().__init__()
        self.fft=fft
        self.register_buffer("window",torch.hann_window(fft))
        c=4;layers=[]
        for i in range(4):
            d=width*2**i if fidelity else min(width*2**i,128)
            layers.append(nn.utils.parametrizations.weight_norm(nn.Conv2d(c,d,(5,3),stride=(2,2 if i else 1),padding=(2,1))))
            c=d
        self.layers=nn.ModuleList(layers)
        self.score=nn.Conv2d(c,1,3,padding=1)
    def forward(self,x):
        with torch.autocast(device_type=x.device.type,enabled=False):
            s=torch.stft(x.float().flatten(0,1),self.fft,self.fft//4,window=self.window,return_complex=True,pad_mode="constant")
            s=s.reshape(x.shape[0],2,s.shape[-2],s.shape[-1])/self.fft**.5
            # compress magnitude without removing phase or L/R structure.
            s=s/(s.abs()+1e-5).sqrt()
            x=torch.cat([s.real,s.imag],dim=1)
        features=[]
        for layer in self.layers:
            x=F.leaky_relu(layer(x),.2);features.append(x)
        return self.score(x),features

class HQCritic(nn.Module):
    """Three waveform scales, five periodic views, three complex STFT views."""
    def __init__(self,width=16,sr=12000,fidelity=False):
        super().__init__()
        self.fidelity=fidelity
        self.wave=MultiScaleCritic(width,3,fidelity)
        self.periods=nn.ModuleList(PeriodCritic(width,p,fidelity) for p in (2,3,5,7,11))
        self.spectra=nn.ModuleList(SpectrumCritic(width,n*sr//12000,fidelity) for n in ((64,128,256,512,1024) if fidelity else (128,256,512)))
    def forward(self,x):
        return self.wave(x)+[c(x) for c in self.periods]+[c(x) for c in self.spectra]

