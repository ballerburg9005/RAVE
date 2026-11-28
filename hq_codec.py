"""RAVE v2-derived offline stereo HQ codec.
New weights, no spectrogram vocoder. CC BY-NC 4.0; see LICENSE.
Reference: upstream RAVE EncoderV2, GeneratorV2, NoiseGeneratorV2.
Resize convolution and correlated overlap-add noise are ASMR-specific variants.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm
from pqmf import PQMF

RATIOS={12000:[4,2,2,2],24000:[4,4,2,2],48000:[4,4,4,2]}

def conv(a,b,k,**kw):
    return weight_norm(nn.Conv1d(a,b,k,**kw))


def initialize_signal_path(module):
    # Initialize the underlying weight-normalization direction AND magnitude.
    # Default Conv1d initialization attenuates signals through this deep stack.
    for layer in module.modules():
        if isinstance(layer,(nn.Conv1d,nn.ConvTranspose1d)) and hasattr(layer,"parametrizations"):
            p=layer.parametrizations.weight
            with torch.no_grad():
                nn.init.kaiming_normal_(p.original1,a=.2,mode="fan_in",nonlinearity="leaky_relu")
                dims=tuple(range(1,p.original1.ndim))
                p.original0.copy_(p.original1.square().sum(dims,keepdim=True).sqrt())
                if layer.bias is not None:layer.bias.zero_()

class DilatedResidual(nn.Module):
    def __init__(self,c,d,scale=1.):
        super().__init__()
        self.scale=scale
        self.net=nn.Sequential(nn.LeakyReLU(.2),conv(c,c,3,padding=d,dilation=d,bias=False),
                               nn.LeakyReLU(.2),conv(c,c,1,bias=False))
    def forward(self,x):return x+self.scale*self.net(x)

class Upsample(nn.Module):
    def __init__(self,c,d,r,mode):
        super().__init__()
        self.r=r;self.mode=mode
        self.net=(conv(c,d,2*r+1,padding=r,bias=False) if mode=="resize"
                  else weight_norm(nn.ConvTranspose1d(c,d,2*r,stride=r,padding=r//2,bias=False)))
    def forward(self,x):
        if self.mode=="resize":x=F.interpolate(x,scale_factor=self.r,mode="nearest")
        return self.net(x)

class StereoFilteredNoise(nn.Module):
    """Learned subband spectra and signed L/R covariance, overlap-add excitation.

    Filtered random excitation is distinct from deterministic waveform synthesis.
    Evaluation uses a stateless index-based seed so overlapping decode windows
    share the same excitation at identical absolute positions.
    """
    def __init__(self,width,sr,bands=16,coherence="real"):
        super().__init__()
        if coherence not in ("real","complex"):raise ValueError("Invalid noise coherence")
        self.coherence=coherence;self.controls=4 if coherence=="complex" else 3
        self.bands=bands;self.h=sr//1500;self.win=2*self.h;self.bins=self.h+1
        self.head=nn.Sequential(conv(width,max(32,width),3,padding=1),
                                nn.LeakyReLU(.2),nn.Conv1d(max(32,width),self.controls*bands*self.bins,1))
        with torch.no_grad():
            self.head[-1].weight.mul_(.05)
            self.head[-1].bias[:2*bands*self.bins].fill_(-8.)
            self.head[-1].bias[2*bands*self.bins:].zero_()
        self.register_buffer("window",torch.hann_window(self.win).sqrt())
    def excitation(self,b,frames,device,offset):
        shape=(b,2,self.bands,frames,self.win)
        if self.training:
            return torch.randn(shape,device=device,dtype=torch.float32)
        # Each frame/sample has a unique deterministic counter. No use of
        # global RNG during inference, and no repeating noise at block seams.
        frame=torch.arange(frames,device=device,dtype=torch.int64)+offset//self.h
        stream=torch.arange(b*2*self.bands,device=device,dtype=torch.int64).reshape(b,2,self.bands,1,1)
        pos=torch.arange(self.win,device=device,dtype=torch.int64)
        x=(frame[None,None,None,:,None]*self.win+pos+stream*1000000007+73421)&0xffffffff
        x=((x^(x>>16))*0x45d9f3b)&0xffffffff
        x=((x^(x>>16))*0x45d9f3b)&0xffffffff
        x=x^(x>>16)
        return (x.float()/4294967296.-.5)*math.sqrt(12.)
    def forward(self,x,offset=0):
        b,_,t=x.shape
        if t%self.h:raise ValueError("Noise frame geometry mismatch")
        pooled=F.avg_pool1d(F.pad(x,(self.h,self.h),mode="replicate"),self.win,self.h)
        controls=self.head(pooled).float().reshape(b,self.controls,self.bands,self.bins,-1).permute(0,1,2,4,3)
        with torch.autocast(device_type=x.device.type,enabled=False):
            amp=F.softplus(controls[:,:2]).clamp_max(2.)
            if self.coherence=="complex":
                # Map unconstrained real/imaginary coefficients into the unit
                # disk; real DC/Nyquist endpoints satisfy Hermitian symmetry.
                re,im=controls[:,2],controls[:,3]
                edge=torch.ones(self.bins,device=x.device);edge[[0,-1]]=0
                im=im*edge
                scale=.995/torch.sqrt(1+re.square()+im.square())
                rho=torch.complex(re*scale,im*scale)
            else:rho=controls[:,2].tanh()*.995
            e=torch.fft.rfft(self.excitation(b,controls.shape[-2],x.device,offset),dim=-1)
            left=e[:,0];right=rho.conj()*left+torch.sqrt((1-rho.abs().square()).clamp_min(1e-6))*e[:,1]
            z=torch.fft.irfft(torch.stack([left,right],1)*amp,n=self.win,dim=-1)
            z=z*self.window
            n=z.shape[-2];z=z.reshape(b*2*self.bands,n,self.win).transpose(1,2)
            # Square-root Hann with 50% overlap has constant summed squared
            # window weight; independent excitation therefore keeps variance.
            y=F.fold(z,(1,t+2*self.h),(1,self.win),stride=(1,self.h))
            return y.reshape(b,2*self.bands,t+2*self.h)[...,self.h:self.h+t]

class HQDecoder(nn.Module):
    def __init__(self,width,dim,ratios,dilations,sr,upsample,noise_coherence,signal_path):
        super().__init__()
        c=width*2**len(ratios)
        net=[conv(dim,c,3,padding=1)]
        for r,ds in zip(reversed(ratios),reversed(dilations)):
            net.extend([nn.LeakyReLU(.2),Upsample(c,c//2,r,upsample)])
            c//=2
            net.extend(DilatedResidual(c,d,.2 if signal_path=="scaled" else 1.) for d in ds)
        self.net=nn.Sequential(*net,nn.LeakyReLU(.2))
        self.wave=conv(c,64,7,padding=3)
        self.noise=StereoFilteredNoise(c,sr,coherence=noise_coherence)
        self.signal_path=signal_path
        if signal_path=="scaled":
            initialize_signal_path(self.net)
            # A small initial output avoids large noise/constant predictions.
            with torch.no_grad():
                self.wave.parametrizations.weight.original0.mul_(.1)
                self.wave.bias.zero_()
    def forward(self,z,offset=0,noise=True,noise_scale=1.):
        h=self.net(z)
        wave,amp=self.wave(h).float().chunk(2,1)
        clean=wave*amp.sigmoid()
        return torch.tanh(clean+(self.noise(h,offset)*noise_scale if noise and noise_scale>0. else 0.))

class HQCodec(nn.Module):
    def __init__(self,sr=12000,width=48,dim=64,depth=3,architecture="hq",upsample="resize",noise_coherence="real",loss_profile="legacy",signal_path="legacy"):
        super().__init__()
        if loss_profile not in ("legacy","physical"):raise ValueError("Unknown loss profile")
        if signal_path not in ("legacy","scaled"):raise ValueError("Unknown signal path")
        self.signal_path=signal_path
        self.stochastic_scale=1.
        self.loss_profile=loss_profile
        if sr not in RATIOS or depth not in (1,2,3) or upsample not in ("resize","transpose"):
            raise ValueError("Unsupported HQ configuration")
        self.sr,self.dim=sr,dim
        self.ratios=RATIOS[sr];self.hop=16*math.prod(self.ratios)
        self.config=dict(sr=sr,width=width,dim=dim,depth=depth,architecture=architecture,upsample=upsample)
        if noise_coherence!="real":self.config["noise_coherence"]=noise_coherence
        if loss_profile!="legacy":self.config["loss_profile"]=loss_profile
        if signal_path!="legacy":self.config["signal_path"]=signal_path
        self.pqmf=PQMF()
        ds=[1,3,9][:depth]
        dilation=[ds,ds,ds,ds[:2]]
        c=width;enc=[conv(32,c,7,padding=3,bias=False)]
        stride=1;radius=3
        for r,d in zip(self.ratios,dilation):
            enc.extend(DilatedResidual(c,j,.2 if signal_path=="scaled" else 1.) for j in d)
            enc.extend([nn.LeakyReLU(.2),conv(c,c*2,2*r,stride=r,padding=r//2,bias=False)])
            radius+=(sum(d)+r)*stride;stride*=r;c*=2
        head=nn.Conv1d(c,2*dim,3,padding=1)
        with torch.no_grad():head.bias[dim:].fill_(-5.)
        enc.extend([nn.LeakyReLU(.2),weight_norm(head)])
        self.encoder=nn.Sequential(*enc)
        self.decoder=HQDecoder(width,dim,self.ratios,dilation,sr,upsample,noise_coherence,signal_path)
        if signal_path=="scaled":
            initialize_signal_path(self.encoder)
            with torch.no_grad():
                head.parametrizations.weight.original0.mul_(.25)
                head.bias[dim:].fill_(-8.)
        # Conservative per-side receptive field estimate, including PQMF
        # filter support and noise conditioning. Used for valid-signal crop.
        radius+=stride
        self.context_frames=math.ceil((radius*16+self.pqmf.hk.shape[-1]+4*self.hop)/self.hop)
        self.valid_margin=2*self.context_frames*self.hop
    def distribution(self,x):
        if x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]%self.hop:raise ValueError("Expected aligned stereo input")
        sub=self.pqmf(x)
        if self.signal_path=="scaled":sub=sub*32.
        mean,logvar=self.encoder(sub).float().chunk(2,1)
        return mean,logvar.clamp(-10,4)
    def encode(self,x):return self.distribution(x)[0]
    def decode(self,z,offset=0,noise=True):
        return self.pqmf.inverse(self.decoder(z,offset*self.hop//16,noise,self.stochastic_scale))
    def forward(self,x,structure_only=False):
        mean,logvar=self.distribution(x)
        z=mean+torch.randn_like(mean)*torch.exp(.5*logvar)*self.stochastic_scale if self.training and not structure_only else mean
        kl=.5*(mean.square()+logvar.exp()-logvar-1).mean()
        return self.decode(z,noise=not structure_only),kl

class HQAudioLoss(nn.Module):
    """Per-example, per-channel and per-band normalized waveform objective.

    Multiresolution magnitude and subband losses measure texture without
    assuming all stochastic fine phase can be reproduced. Complex stereo
    covariance, short envelopes and a smaller waveform term preserve cues.
    """
    def __init__(self,ae):
        super().__init__()
        self.sr=ae.sr;self.margin=ae.valid_margin;self.pqmf=PQMF()
        self.scales=[128*ae.sr//12000,256*ae.sr//12000,512*ae.sr//12000,1024*ae.sr//12000]
        self.sub_scales=[n*ae.sr//12000 for n in (32,64)] if ae.loss_profile=="physical" else [32,64]
        for n in sorted(set(self.scales+self.sub_scales)):
            self.register_buffer(f"w{n}",torch.hann_window(n))
        self.last={}
    def crop(self,x):
        m=self.margin
        return x[...,m:-m] if x.shape[-1]>=2*m+self.sr//4 else x
    def spec(self,x,n):
        z=torch.stft(x.flatten(0,1),n,n//4,window=getattr(self,f"w{n}"),return_complex=True,pad_mode="constant")
        return z.reshape(x.shape[0],x.shape[1],n//2+1,-1)/math.sqrt(n)
    def balanced(self,a,b,floor):
        dims=tuple(range(2,a.ndim))
        return ((a-b).abs().mean(dims)/(a.abs().mean(dims).detach()+floor)).mean()
    def forward(self,x,y):
        with torch.autocast(device_type=x.device.type,enabled=False):
            x,y=self.crop(x.float()),self.crop(y.float())
            def views(v):
                l,r=v.unbind(1)
                return torch.stack([l,r,(l+r)*.5,(l-r)*.5],1)
            a,b=views(x),views(y)
            waveform=self.balanced(a,b,1e-4)
            spectral=0.;coherence=0.
            for n in self.scales:
                u,v=self.spec(a,n),self.spec(b,n)
                p,q=u.abs(),v.abs()
                # Equal contribution of four frequency regions and each
                # example/view; absolute floor bounds near-silent gradients.
                for aa,bb in zip(torch.tensor_split(p,4,dim=2),torch.tensor_split(q,4,dim=2)):
                    spectral+=self.balanced(aa,bb,1e-4)/4
                spectral+=(torch.log1p(p/1e-4)-torch.log1p(q/1e-4)).abs().mean()*.5
                def cov(z):
                    l,r=z[:,0],z[:,1]
                    def smooth(v):
                        shape=v.shape
                        return F.avg_pool1d(v.reshape(-1,1,shape[-1]),5,1,2,count_include_pad=False).reshape(shape)
                    power=smooth(l.abs().square()+r.abs().square())
                    cross=l*r.conj()
                    c=torch.complex(smooth(cross.real),smooth(cross.imag))
                    return 2*c/(power+1e-8),power
                cu,power=cov(u);cv,_=cov(v)
                # Balance bands and examples, not global loudness.
                w=(power/(power+1e-8)).detach()
                coherence+=((w*(cu-cv).abs()).flatten(1).sum(1)/w.flatten(1).sum(1).clamp_min(1)).mean()
            spectral/=len(self.scales);coherence/=len(self.scales)
            # Direct multiband spectral loss detects weak high-frequency
            # structure that fullband STFT losses can underweight.
            aa,bb=self.pqmf(x),self.pqmf(y)
            sub=0.
            for n in self.sub_scales:
                u,v=self.spec(aa,n).abs(),self.spec(bb,n).abs()
                sub+=.5*(self.balanced(u,v,3e-5)+.5*(torch.log1p(u/3e-5)-torch.log1p(v/3e-5)).abs().mean())
            env=0.
            for ms in (10,40):
                k=min(x.shape[-1],max(2,round(self.sr*ms/1000)))
                p=F.avg_pool1d(a.square(),k,k//2)
                q=F.avg_pool1d(b.square(),k,k//2)
                env+=(torch.log(p+1e-8)-torch.log(q+1e-8)).abs().mean()*.25
            total=.15*waveform+spectral+.5*sub+.3*coherence+.2*env
            self.last={k:v.detach() for k,v in dict(waveform=waveform,spectral=spectral,subband=sub,coherence=coherence,envelope=env).items()}
            return total

def augment_stereo(x,y):
    """Same physically coherent channel swap and gain on both paired signals."""
    b=x.shape[0];flip=torch.rand(b,1,1,device=x.device)<.5
    gain=10**((torch.rand(b,1,1,device=x.device)*9-6)/20)
    return torch.where(flip,x.flip(1),x)*gain,torch.where(flip,y.flip(1),y)*gain
