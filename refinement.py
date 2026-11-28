"""Experimental RAVE-style frozen-encoder adversarial decoder refinement.
Compact joint-stereo waveform critics; no pretrained models or new latent geometry.
"""
import torch
from torch import nn
from torch.nn import functional as F

class WaveCritic(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        self.layers=nn.ModuleList()
        c=2
        for i in range(4):
            out=width*2**i
            self.layers.append(nn.Conv1d(c,out,15 if i==0 else 9,stride=2 if i==0 else 4,padding=7 if i==0 else 4))
            c=out
        self.score=nn.Conv1d(c,1,3,padding=1)
    def forward(self,x):
        features=[]
        for layer in self.layers:
            x=F.leaky_relu(layer(x),.2)
            features.append(x)
        return self.score(x),features

class MultiScaleCritic(nn.Module):
    def __init__(self,width=16,scales=3):
        super().__init__()
        self.critics=nn.ModuleList([WaveCritic(width) for _ in range(scales)])
    def forward(self,x):
        outputs=[]
        for i,critic in enumerate(self.critics):
            if i: x=F.avg_pool1d(x,4,stride=2,padding=1,count_include_pad=False)
            outputs.append(critic(x))
        return outputs

def discriminator_loss(real,fake):
    return sum(F.relu(1-r).mean()+F.relu(1+f).mean() for (r,_),(f,_) in zip(real,fake))/len(real)

def generator_losses(real,fake,relative=False):
    adv=-sum(f.mean() for f,_ in fake)/len(fake)
    fm=sum(sum((r.detach()-f).abs().mean()/(r.detach().abs().mean()+1e-3) if relative else (r.detach()-f).abs().mean() for r,f in zip(rs,fs))/len(rs)
           for (_,rs),(_,fs) in zip(real,fake))/len(real)
    return adv,fm

def refine_update(ae,critic,x,opt_g,opt_d,lossfn,adv_weight,fm_weight,update_generator=True,update_discriminator=True):
    # Use the exact representation cached by prepare (posterior mean).
    ae.eval()
    with torch.no_grad(): z=ae.encode(x)
    hq=isinstance(critic,HQCritic)
    crop=lossfn.crop if hq else lambda v:v
    target=crop(x)
    ae.decoder.train()
    dloss=None
    if update_discriminator:
        critic.requires_grad_(True)
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad(): fake=crop(ae.decode(z))
        dloss=discriminator_loss(critic(target),critic(fake))
        if not torch.isfinite(dloss): raise RuntimeError("Nonfinite discriminator loss")
        dloss.backward()
        nn.utils.clip_grad_norm_(critic.parameters(),5,error_if_nonfinite=True)
        opt_d.step()
    if not update_generator: return dict(discriminator=dloss.item())
    critic.requires_grad_(False)
    opt_g.zero_grad(set_to_none=True)
    ae.decoder.train()
    try:
        y=ae.decode(z)
        with torch.no_grad(): real=critic(target)
        adv,fm=generator_losses(real,critic(crop(y)),relative=hq)
        recon=lossfn(x,y)
        loss=recon+adv_weight*adv+fm_weight*fm
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite refinement loss")
        loss.backward()
        nn.utils.clip_grad_norm_(ae.decoder.parameters(),5,error_if_nonfinite=True)
        opt_g.step()
    finally: critic.requires_grad_(True)
    result=dict(loss=loss.item(),recon=recon.item(),adversarial=adv.item(),feature_matching=fm.item())
    if dloss is not None:result["discriminator"]=dloss.item()
    return result


class PeriodCritic(nn.Module):
    """RAVE/HiFi-GAN period discriminator, jointly processing stereo."""
    def __init__(self,width,period):
        super().__init__()
        self.period=period
        layers=[];c=2
        for i in range(4):
            d=min(width*2**i,256)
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
    def __init__(self,width,fft):
        super().__init__()
        self.fft=fft
        self.register_buffer("window",torch.hann_window(fft))
        c=4;layers=[]
        for i in range(4):
            d=min(width*2**i,128)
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
    def __init__(self,width=16,sr=12000):
        super().__init__()
        self.wave=MultiScaleCritic(width,3)
        self.periods=nn.ModuleList(PeriodCritic(width,p) for p in (2,3,5,7,11))
        self.spectra=nn.ModuleList(SpectrumCritic(width,n*sr//12000) for n in (128,256,512))
    def forward(self,x):
        return self.wave(x)+[c(x) for c in self.periods]+[c(x) for c in self.spectra]

