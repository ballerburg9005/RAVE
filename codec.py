"""Offline RAVE v2-small architectural derivative; new weights only.
Reference: archive/upstream-rave/rave/blocks.py EncoderV2, GeneratorV2,
DilatedUnit, VariationalEncoder and core.py AudioDistanceV1.
CC BY-NC 4.0; see LICENSE. Ordinary centered torch convolutions replace streaming.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from pqmf import PQMF

RATIOS={12000:[4,2,2,2],24000:[4,4,2,2],48000:[4,4,4,2]}


class Residual(nn.Module):
    def __init__(self,c,d):
        super().__init__()
        self.net=nn.Sequential(nn.LeakyReLU(.2),nn.Conv1d(c,c,3,padding=d,dilation=d),
                               nn.LeakyReLU(.2),nn.Conv1d(c,c,1))
    def forward(self,x):
        return x+self.net(x)


class Codec(nn.Module):
    def __init__(self,sr=12000,width=16,dim=32,depth=2):
        super().__init__()
        self.sr,self.dim=sr,dim
        self.hop=16*math.prod(RATIOS[sr])
        self.config=dict(sr=sr,width=width,dim=dim,depth=depth)
        self.pqmf=PQMF()
        ratios=RATIOS[sr]
        ds=[1,3,9][:depth]
        enc=[nn.Conv1d(32,width,7,padding=3)]
        c=width
        for r in ratios:
            enc += [Residual(c,d) for d in ds]
            enc += [nn.LeakyReLU(.2),nn.Conv1d(c,c*2,2*r,stride=r,padding=r//2)]
            c*=2
        enc += [nn.LeakyReLU(.2),nn.Conv1d(c,2*dim,3,padding=1)]
        self.encoder=nn.Sequential(*enc)
        with torch.no_grad():
            self.encoder[-1].bias[dim:].fill_(-6)
        dec=[nn.Conv1d(dim,c,3,padding=1)]
        for r in reversed(ratios):
            dec += [nn.LeakyReLU(.2),nn.ConvTranspose1d(c,c//2,2*r,stride=r,padding=r//2)]
            c//=2
            dec += [Residual(c,d) for d in ds]
        dec += [nn.LeakyReLU(.2),nn.Conv1d(c,64,7,padding=3)]
        self.decoder=nn.Sequential(*dec)

    def distribution(self,x):
        if x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]%self.hop:
            raise ValueError("Expected stereo [B,2,T], T divisible by codec hop")
        mean,logvar=self.encoder(self.pqmf(x)).float().chunk(2,1)
        return mean,logvar.clamp(-12,4)

    def encode(self,x):
        return self.distribution(x)[0]

    def decode(self,z):
        wave,amp=self.decoder(z).float().chunk(2,1)
        return self.pqmf.inverse(torch.tanh(wave*torch.sigmoid(amp)))

    def forward(self,x):
        mean,logvar=self.distribution(x)
        z=mean+torch.randn_like(mean)*torch.exp(.5*logvar) if self.training else mean
        kl=.5*(mean.square()+logvar.exp()-logvar-1).mean()
        return self.decode(z),kl


class AudioLoss(nn.Module):
    """RAVE-style multi-resolution linear/log STFT plus stereo/time losses."""
    def __init__(self,sr):
        super().__init__()
        self.scales=[128,256,512,1024] if sr==12000 else ([256,512,1024,2048] if sr==24000 else [512,1024,2048,4096])
        for n in self.scales:
            self.register_buffer(f"w{n}",torch.hann_window(n))

    def forward(self,x,y):
        # FP32 spectral math, with L/R and invertible mid/side views.
        with torch.autocast(device_type=x.device.type,enabled=False):
            x,y=x.float(),y.float()
            def views(v):
                l,r=v.unbind(1)
                return torch.stack([l,r,(l+r)*.5,(l-r)*.5],1)
            a,b=views(x),views(y)
            loss=.25*(a-b).abs().mean()/(a.abs().mean().detach()+1e-3)
            for n in self.scales:
                def spec(v):
                    return torch.stft(v.flatten(0,1),n,n//4,window=getattr(self,f"w{n}"),
                                      return_complex=True,pad_mode="constant").reshape(v.shape[0],4,n//2+1,-1)/math.sqrt(n)
                s,t=spec(a),spec(b)
                u,v=s.abs(),t.abs()
                # Four bands get independent relative spectral error; floor prevents silent bands dominating.
                bands=zip(torch.tensor_split(u,4,dim=2),torch.tensor_split(v,4,dim=2))
                lin=sum((i-j).abs().mean()/(i.mean().detach()+.002) for i,j in bands)/4
                log=(torch.log1p(100*u)-torch.log1p(100*v)).abs().mean()
                # Energy-weighted complex stereo cross-spectrum, no angle discontinuity.
                cs=s[:,0]*s[:,1].conj()
                ct=t[:,0]*t[:,1].conj()
                spatial=(cs-ct).abs().mean()/(cs.abs().mean().detach()+1e-4)
                loss=loss+(lin+log+.1*spatial)/len(self.scales)
            return loss


class SpatialLoss(nn.Module):
    """Local stereo covariance and envelope objective. Optional A/B experiment.
    Match relative phase/coherence, not arbitrary absolute noise phase.
    """
    def __init__(self,sr):
        super().__init__()
        self.sr=sr
        self.nfft=256*sr//12000
        self.register_buffer("window",torch.hann_window(self.nfft))

    def forward(self,x,y):
        with torch.autocast(device_type=x.device.type,enabled=False):
            x,y=x.float(),y.float()
            floor=1e-6
            env=0.
            for ms in (10,40):
                k=min(x.shape[-1],max(2,round(self.sr*ms/1000)))
                def energy(v): return F.avg_pool1d(v.square(),k,stride=max(1,k//2))
                p,q=energy(x),energy(y)
                env=env+.25*(torch.log(p+floor)-torch.log(q+floor)).abs().mean()
            def spec(v):
                b,c,n=v.shape
                z=torch.stft(v.reshape(b*c,n),self.nfft,self.nfft//4,window=self.window,
                             return_complex=True,pad_mode="constant")
                return z.reshape(b,c,z.shape[-2],z.shape[-1])/math.sqrt(self.nfft)
            def smooth(v):
                shape=v.shape
                return F.avg_pool1d(v.reshape(-1,1,shape[-1]),5,stride=1,padding=2,
                                    count_include_pad=False).reshape(shape)
            def cues(z):
                power=smooth(z.real.square()+z.imag.square())
                cross=z[:,0]*z[:,1].conj()
                cross=torch.complex(smooth(cross.real),smooth(cross.imag))
                total=power.sum(1)
                coherence=2*cross/(total+2*floor)
                ild=torch.log(power[:,0]+floor)-torch.log(power[:,1]+floor)
                return total,coherence,ild
            p,cs,ild=cues(spec(x))
            q,ct,jld=cues(spec(y))
            weight=(p/(p+2*floor)).detach()
            def average(v):
                return ((v*weight).flatten(1).sum(1)/weight.flatten(1).sum(1).clamp_min(1.)).mean()
            level=.5*average((ild-jld).abs())
            phase=average((cs-ct).abs())
            total=.5*env+.25*level+.5*phase
            return total,dict(envelope=env,ild=level,complex_spatial=phase)
