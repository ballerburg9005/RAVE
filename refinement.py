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

def generator_losses(real,fake):
    adv=-sum(f.mean() for f,_ in fake)/len(fake)
    fm=sum(sum((r.detach()-f).abs().mean() for r,f in zip(rs,fs))/len(rs)
           for (_,rs),(_,fs) in zip(real,fake))/len(real)
    return adv,fm

def refine_update(ae,critic,x,opt_g,opt_d,lossfn,adv_weight,fm_weight,update_generator=True):
    # Use the exact representation cached by prepare (posterior mean).
    ae.eval()
    with torch.no_grad(): z=ae.encode(x)
    critic.requires_grad_(True)
    opt_d.zero_grad(set_to_none=True)
    with torch.no_grad(): fake=ae.decode(z)
    dloss=discriminator_loss(critic(x),critic(fake))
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
        with torch.no_grad(): real=critic(x)
        adv,fm=generator_losses(real,critic(y))
        recon=lossfn(x,y)
        loss=recon+adv_weight*adv+fm_weight*fm
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite refinement loss")
        loss.backward()
        nn.utils.clip_grad_norm_(ae.decoder.parameters(),5,error_if_nonfinite=True)
        opt_g.step()
    finally: critic.requires_grad_(True)
    return dict(discriminator=dloss.item(),loss=loss.item(),recon=recon.item(),adversarial=adv.item(),feature_matching=fm.item())
