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
HIGH_RATE_RATIOS={
    2:{12000:[2,2,2,2],24000:[4,2,2,2],48000:[4,4,2,2]},
    4:{12000:[2,2,2,1],24000:[2,2,2,2],48000:[4,2,2,2]},
}

def initialize_full_residuals(module):
    # Small initial weights, not a permanent constraint on residual strength.
    initialize_signal_path(module)
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer,DilatedResidual):
                layer.net[-1].parametrizations.weight.original0.mul_(.2)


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
        self.net=(conv(c,d,2*r+1,padding=r,bias=False) if mode=="resize" or r==1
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
    def __init__(self,width,sr,bands=16,coherence="real",fidelity=False,slow=False):
        super().__init__()
        if coherence not in ("real","complex"):raise ValueError("Invalid noise coherence")
        self.coherence=coherence;self.controls=4 if coherence=="complex" else 3
        self.fidelity=fidelity;self.slow=slow
        self.bands=bands;self.h=sr//(3000 if fidelity and not slow else 1500);self.win=2*self.h;self.bins=self.h+1
        if fidelity:
            self.pool=nn.Conv1d(width,width,self.win,stride=self.h,groups=width,bias=False)
            nn.init.constant_(self.pool.weight,1./self.win)
        self.head=nn.Sequential(conv(width,max(32,width),3,padding=1),
                                nn.LeakyReLU(.2),nn.Conv1d(max(32,width),self.controls*bands*self.bins,1))
        with torch.no_grad():
            self.head[-1].weight.mul_(.05)
            self.head[-1].bias[:2*bands*self.bins].fill_(-6.5 if fidelity else -8.)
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
        x=(frame[None,None,None,:,None]*self.win+pos+stream*1000000007+73421+(17379019 if self.slow else 0))&0xffffffff
        x=((x^(x>>16))*0x45d9f3b)&0xffffffff
        x=((x^(x>>16))*0x45d9f3b)&0xffffffff
        x=x^(x>>16)
        return (x.float()/4294967296.-.5)*math.sqrt(12.)
    def forward(self,x,offset=0):
        b,_,t=x.shape
        if t%self.h:raise ValueError("Noise frame geometry mismatch")
        padded=F.pad(x,(self.h,self.h),mode="replicate")
        pooled=self.pool(padded) if self.fidelity else F.avg_pool1d(padded,self.win,self.h)
        controls=self.head(pooled).float().reshape(b,self.controls,self.bands,self.bins,-1).permute(0,1,2,4,3)
        with torch.autocast(device_type=x.device.type,enabled=False):
            amp=F.softplus(controls[:,:2])
            if not self.fidelity:amp=amp.clamp_max(2.)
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
    def __init__(self,width,dim,ratios,dilations,sr,upsample,noise_coherence,signal_path,fidelity=False):
        super().__init__()
        c=width*2**len(ratios)
        net=[conv(dim,c,3,padding=1)]
        for r,ds in zip(reversed(ratios),reversed(dilations)):
            net.extend([nn.LeakyReLU(.2),Upsample(c,c//2,r,upsample)])
            c//=2
            net.extend(DilatedResidual(c,d,.2 if signal_path=="scaled" else 1.) for d in ds)
        self.net=nn.Sequential(*net,nn.LeakyReLU(.2))
        self.wave=conv(c,64,7,padding=3)
        self.noise=StereoFilteredNoise(c,sr,coherence=noise_coherence,fidelity=fidelity)
        self.noise_long=StereoFilteredNoise(c,sr,coherence=noise_coherence,fidelity=True,slow=True) if fidelity else None
        self.signal_path=signal_path
        if signal_path in ("scaled","full"):
            (initialize_full_residuals if signal_path=="full" else initialize_signal_path)(self.net)
            # A small initial output avoids large noise/constant predictions.
            with torch.no_grad():
                self.wave.parametrizations.weight.original0.mul_(.1)
                self.wave.bias.zero_()
    def forward(self,z,offset=0,noise=True,noise_scale=1.):
        h=self.net(z)
        wave,amp=self.wave(h).float().chunk(2,1)
        clean=wave*amp.sigmoid()
        if noise and noise_scale>0.:
            excitation=self.noise(h,offset)
            if self.noise_long is not None:excitation=excitation+self.noise_long(h,offset)
            clean=clean+excitation*noise_scale
        return torch.tanh(clean)

class TransientEncoder(nn.Module):
    """Sample-domain polyphase encoder; every fast token sees signed samples.

    The slow branch is unchanged. Fast posterior coordinates are packed in
    chronological order into each slow frame for the existing cache API.
    No input waveform is passed around the latent bottleneck.
    """
    def __init__(self,base,hop,stride,dim,width=128):
        super().__init__()
        self.base=base;self.hop=hop;self.stride=stride;self.dim=dim
        self.fast=nn.Sequential(nn.Conv1d(2*stride,width,3,padding=1),
            DilatedResidual(width,1),DilatedResidual(width,2),
            nn.LeakyReLU(.2),nn.Conv1d(width,2*dim,1))
        with torch.no_grad():
            self.fast[-1].weight.mul_(.1)
            self.fast[-1].bias.zero_()
            self.fast[-1].bias[dim:].fill_(-5.)
    def pack(self,x):
        b,d,n=x.shape
        return x.reshape(b,d,n//(self.hop//self.stride),self.hop//self.stride).permute(0,3,1,2).reshape(b,-1,n//(self.hop//self.stride))
    def forward(self,sub,raw):
        slow_mu,slow_lv=self.base(sub).float().chunk(2,1)
        b,_,n=raw.shape
        # Polyphase layout keeps exact within-token sample order and polarity.
        x=raw.reshape(b,2,n//self.stride,self.stride).permute(0,1,3,2).reshape(b,2*self.stride,n//self.stride)
        mu,lv=self.fast(x*8.).float().chunk(2,1)
        return torch.cat((slow_mu,self.pack(mu),slow_lv,self.pack(lv)),1)


class TransientRenderer(nn.Module):
    """Learned overlapping sample-domain residual conditioned on both rates."""
    def __init__(self,slow_dim,fast_dim,hop,stride,width=128):
        super().__init__()
        self.fast_dim=fast_dim;self.factor=hop//stride
        self.input=nn.Conv1d(slow_dim+fast_dim,width,3,padding=1)
        self.net=nn.Sequential(DilatedResidual(width,1),DilatedResidual(width,2),DilatedResidual(width,4),nn.LeakyReLU(.2))
        self.wave=nn.ConvTranspose1d(width,2,2*stride,stride=stride,padding=stride//2)
        with torch.no_grad():
            self.wave.weight.mul_(.02);self.wave.bias.zero_()
    def forward(self,slow,packed):
        b,_,n=slow.shape
        fast=packed.reshape(b,self.factor,self.fast_dim,n).permute(0,2,3,1).reshape(b,self.fast_dim,n*self.factor)
        h=self.input(torch.cat((slow.repeat_interleave(self.factor,dim=-1),fast),1))
        return self.wave(self.net(h)).float()


class HQCodec(nn.Module):
    def __init__(self,sr=12000,width=48,dim=64,depth=3,architecture="hq",upsample="resize",noise_coherence="real",loss_profile="legacy",signal_path="legacy",fidelity=False,latent_rate_multiplier=1,transient_dim=0,transient_stride=64):
        super().__init__()
        if loss_profile not in ("legacy","physical","fidelity","fidelity-v2","fidelity-v3","rave"):raise ValueError("Unknown loss profile")
        if signal_path not in ("legacy","scaled","full"):raise ValueError("Unknown signal path")
        self.signal_path=signal_path
        self.fidelity=fidelity
        self.stochastic_scale=1.
        self.loss_profile=loss_profile
        if sr not in RATIOS or depth not in (1,2,3) or upsample not in ("resize","transpose"):
            raise ValueError("Unsupported HQ configuration")
        self.sr,self.dim=sr,dim
        if latent_rate_multiplier not in (1,2,4):raise ValueError("Invalid latent rate multiplier")
        self.ratios=(RATIOS if latent_rate_multiplier==1 else HIGH_RATE_RATIOS[latent_rate_multiplier])[sr]
        self.hop=16*math.prod(self.ratios)
        self.base_dim=dim
        self.transient_dim=transient_dim
        self.transient_stride=transient_stride
        if transient_dim:
            if sr!=48000 or not fidelity or transient_dim<1 or transient_stride not in (32,64,128) or self.hop%transient_stride:
                raise ValueError("Transient path requires native 48 kHz fidelity geometry")
            self.dim=dim+transient_dim*(self.hop//transient_stride)
        self.config=dict(sr=sr,width=width,dim=dim,depth=depth,architecture=architecture,upsample=upsample)
        if noise_coherence!="real":self.config["noise_coherence"]=noise_coherence
        if loss_profile!="legacy":self.config["loss_profile"]=loss_profile
        if signal_path!="legacy":self.config["signal_path"]=signal_path
        if fidelity:self.config["fidelity"]=True
        if latent_rate_multiplier!=1:self.config["latent_rate_multiplier"]=latent_rate_multiplier
        if transient_dim:self.config.update(transient_dim=transient_dim,transient_stride=transient_stride)
        self.pqmf=PQMF()
        ds=[1,3,9][:depth]
        dilation=[ds,ds,ds,ds[:2]]
        c=width;enc=[conv(32,c,7,padding=3,bias=False)]
        stride=1;radius=3
        for r,d in zip(self.ratios,dilation):
            enc.extend(DilatedResidual(c,j,.2 if signal_path=="scaled" else 1.) for j in d)
            enc.extend([nn.LeakyReLU(.2),conv(c,c*2,2*r if r>1 else 3,stride=r,padding=r//2 if r>1 else 1,bias=False)])
            radius+=(sum(d)+r)*stride;stride*=r;c*=2
        head=nn.Conv1d(c,2*dim,3,padding=1)
        with torch.no_grad():head.bias[dim:].fill_(-5.)
        enc.extend([nn.LeakyReLU(.2),weight_norm(head)])
        self.encoder=nn.Sequential(*enc)
        self.decoder=HQDecoder(width,dim,self.ratios,dilation,sr,upsample,noise_coherence,signal_path,fidelity)
        if signal_path in ("scaled","full"):
            (initialize_full_residuals if signal_path=="full" else initialize_signal_path)(self.encoder)
            with torch.no_grad():
                head.parametrizations.weight.original0.mul_(.25)
                head.bias[dim:].fill_(-4.5 if fidelity else -8.)
        if transient_dim:
            self.encoder=TransientEncoder(self.encoder,self.hop,transient_stride,transient_dim)
            self.decoder.transient=TransientRenderer(dim,transient_dim,self.hop,transient_stride)
        # Conservative per-side receptive field estimate, including PQMF
        # filter support and noise conditioning. Used for valid-signal crop.
        radius+=stride
        self.context_frames=math.ceil((radius*16+self.pqmf.hk.shape[-1]+4*self.hop)/self.hop)
        self.valid_margin=2*self.context_frames*self.hop
    def distribution(self,x):
        if x.ndim!=3 or x.shape[1]!=2 or x.shape[-1]%self.hop:raise ValueError("Expected aligned stereo input")
        sub=self.pqmf(x)
        if self.signal_path in ("scaled","full"):sub=sub*32.
        encoded=self.encoder(sub,x) if self.transient_dim else self.encoder(sub)
        mean,logvar=encoded.float().chunk(2,1)
        if self.fidelity:
            return mean,2*(F.softplus(logvar)+1e-4).log()
        return mean,logvar.clamp(-10,4)
    def encode(self,x):return self.distribution(x)[0]
    def decode(self,z,offset=0,noise=True,return_slow=False):
        slow=z[:,:self.base_dim] if self.transient_dim else z
        base=self.pqmf.inverse(self.decoder(slow,offset*self.hop//16,noise,self.stochastic_scale))
        y=base
        if self.transient_dim:y=y+self.decoder.transient(slow,z[:,self.base_dim:])
        return (y,base) if return_slow else y
    def forward(self,x,structure_only=False,return_slow=False):
        mean,logvar=self.distribution(x)
        z=mean+torch.randn_like(mean)*torch.exp(.5*logvar)*self.stochastic_scale if self.training and not structure_only else mean
        kl=.5*(mean.square()+logvar.exp()-logvar-1).mean()
        if return_slow:
            y,base=self.decode(z,noise=not structure_only,return_slow=True)
            return y,kl,base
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
        self.profile=ae.loss_profile
        self.fine=self.profile in ("fidelity","fidelity-v2","fidelity-v3")
        self.robust=self.profile in ("fidelity-v2","fidelity-v3")
        self.micro=self.profile=="fidelity-v3"
        self.scales=[n*ae.sr//12000 for n in ((64,128,256,512,1024,2048) if self.fine else (128,256,512,1024))]
        self.sub_scales=[n*ae.sr//12000 for n in (8,16,32,64,128)] if self.fine else ([n*ae.sr//12000 for n in (32,64)] if self.profile=="physical" else [32,64])
        if self.profile=="rave":self.scales=self.sub_scales=[128,256,512,1024,2048]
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
    def spectral_distance(self,a,b,floor):
        if not self.fine:return self.balanced(a,b,floor)
        dims=tuple(range(2,a.ndim))
        return ((a-b).square().mean(dims)/(a.square().mean(dims).detach()+floor**2)).mean()
    def robust_spectral_distance(self,a,b,reference_rms):
        # A common per-recording floor prevents nearly empty regions or a
        # quiet stereo side/subband from dominating all audible signal.
        # The pseudo-Huber form is quadratic near a match and linear for
        # large errors. No band is discarded, even when the target is zero.
        dims=tuple(range(2,a.ndim))
        floor=(.03*reference_rms).clamp_min(1e-5)
        ratio=(a-b).square().mean(dims)/(a.square().mean(dims).detach()+floor.square())
        return (torch.sqrt(1+ratio)-1).mean()
    def robust_log_distance(self,a,b,reference_rms):
        floor=(.003*reference_rms).clamp_min(1e-6)[...,None,None]
        return (torch.log1p(a/floor)-torch.log1p(b/floor)).abs().mean()
    def amplitude_distance(self,x,y):
        # Preserve the actual amplitude of attacks and sustained events,
        # independently of weak-band ratios. Normalize per recording, not
        # per window/channel, and use the same scale for both ears.
        scale=x.square().mean((1,2),keepdim=True).detach().clamp_min(1e-8).sqrt()
        total=x.new_zeros(())
        for ms in (1,2,5,10,40):
            k=max(1,round(self.sr*ms/1000))
            if x.shape[-1]<k:continue
            peak_a=F.max_pool1d(x.abs(),k,k);peak_b=F.max_pool1d(y.abs(),k,k)
            rms_a=(F.avg_pool1d(x.square(),k,k)+1e-12).sqrt()
            rms_b=(F.avg_pool1d(y.square(),k,k)+1e-12).sqrt()
            total+=((peak_a-peak_b).abs().mean((1,2),keepdim=True)/scale).mean()/10
            total+=((rms_a-rms_b).abs().mean((1,2),keepdim=True)/scale).mean()/10
        return total
    def microtransient_distance(self,x,y):
        # Common recording scale; no gain normalization of actual signals.
        # Local signed extrema, width proxy and phase-sensitive slopes.
        rms=x.square().mean((1,2),keepdim=True).detach().clamp_min(1e-8).sqrt()
        scale=rms.clamp_min(1e-4)
        signed=x.new_zeros(());width=x.new_zeros(())
        for ms in (.125,.25,.5,1.,2.,5.):
            k=max(2,round(self.sr*ms/1000))
            if x.shape[-1]<k:continue
            for sign in (1.,-1.):
                p=F.max_pool1d((sign*x).clamp_min(0),k,k)
                q=F.max_pool1d((sign*y).clamp_min(0),k,k)
                # Relative errors bounded for quiet windows; strong events
                # still contribute, without overwhelming all other audio.
                signed+=((p-q).abs()/(p.detach()+scale)).mean()/12
            p=F.max_pool1d(x.abs(),k,k)
            q=F.max_pool1d(y.abs(),k,k)
            ex=F.avg_pool1d(x.square(),k,k)
            ey=F.avg_pool1d(y.square(),k,k)
            # Energy divided by peak squared measures concentration/width.
            # Weight real active events; suppress false peaks via signed term.
            a=ex/(p.square()+scale.square()*.01)
            b=ey/(q.square()+scale.square()*.01)
            w=(p/(p+scale)).detach()
            width+=(w*(a-b).abs()).mean()/6
        # Emphasize sparse target events without requiring artificially high
        # peaks or penalizing unrelated quiet bands with unbounded ratios.
        k=max(2,round(.02*self.sr))
        local=F.avg_pool1d(x.square(),k,k,ceil_mode=True,count_include_pad=False)
        local=(local.repeat_interleave(k,dim=-1)[...,:x.shape[-1]]+scale.square()*.01).sqrt()
        crest=(x.abs()/(local+scale*.1)).detach()
        weight=crest.clamp(1.,8.)
        event=(crest-4.).clamp(0.,8.)
        err=(x-y).abs()/scale
        shape=(weight*err).mean()
        # Event-normalized component avoids diluting a handful of very
        # short pulses in hundreds of thousands of ordinary samples.
        event_shape=(event*err).sum(-1)/(event.sum(-1)+1.)
        shape=shape+.5*event_shape.mean()
        dx=x.diff(dim=-1);dy=y.diff(dim=-1)
        derr=(dx-dy).abs()/scale
        slope=(torch.maximum(weight[...,1:],weight[...,:-1])*derr).mean()
        edge=torch.maximum(event[...,1:],event[...,:-1])
        slope=slope+.25*((edge*derr).sum(-1)/(edge.sum(-1)+1.)).mean()
        return signed,width,shape,slope
    def rave_reference(self,x,y):
        # Upstream v2 relative squared and log magnitude, fullband and PQMF.
        total=x.new_zeros(())
        for a,b in ((x,y),(self.pqmf(x),self.pqmf(y))):
            for n in self.scales:
                p=self.spec(a,n).abs()*math.sqrt(n)
                q=self.spec(b,n).abs()*math.sqrt(n)
                total=total+(p-q).square().mean()/p.square().mean().detach().clamp_min(1e-12)
                total=total+(torch.log(p+1e-7)-torch.log(q+1e-7)).abs().mean()
        self.last={"rave_spectral":total.detach()}
        return total
    def transient_loss(self,x,y,aa,bb):
        peak=x.new_zeros(());energy=x.new_zeros(());attack=x.new_zeros(())
        for a,b,rate in ((x,y,self.sr),(aa,bb,self.sr/16)):
            for ms in (1,2,5,10):
                k=max(1,round(rate*ms/1000))
                if a.shape[-1]<2*k:continue
                p=F.avg_pool1d(a.square(),k,k)
                q=F.avg_pool1d(b.square(),k,k)
                lp=(p+1e-10).log();lq=(q+1e-10).log()
                energy=energy+(lp-lq).abs().mean()/8
                attack=attack+(lp.diff(dim=-1)-lq.diff(dim=-1)).abs().mean()/8
                p=F.max_pool1d(a.abs(),k,k)
                q=F.max_pool1d(b.abs(),k,k)
                peak=peak+((p+1e-5).log()-(q+1e-5).log()).abs().mean()/8
        return peak,energy,attack
    def forward(self,x,y):
        with torch.autocast(device_type=x.device.type,enabled=False):
            x,y=self.crop(x.float()),self.crop(y.float())
            if self.profile=="rave":return self.rave_reference(x,y)
            floor=1e-6 if self.fine else 1e-4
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
                if self.robust:
                    scale=p.square().mean((1,2,3)).detach().sqrt()[:,None]
                    for aa,bb in zip(torch.tensor_split(p,4,dim=2),torch.tensor_split(q,4,dim=2)):
                        spectral+=self.robust_spectral_distance(aa,bb,scale)/4
                    # Global spectral term prevents small bands from crowding
                    # out the total energy of strong audible components.
                    spectral+=self.robust_spectral_distance(p.flatten(1,2)[:,None],q.flatten(1,2)[:,None],scale)
                    spectral+=self.robust_log_distance(p,q,scale)
                else:
                    for aa,bb in zip(torch.tensor_split(p,4,dim=2),torch.tensor_split(q,4,dim=2)):
                        spectral+=self.spectral_distance(aa,bb,floor)/4
                    spectral+=(torch.log1p(p/floor)-torch.log1p(q/floor)).abs().mean()*(1. if self.fine else .5)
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
                sub_floor=1e-6 if self.fine else 3e-5
                if self.robust:
                    scale=u.square().mean((1,2,3)).detach().sqrt()[:,None]
                    sub+=(self.robust_spectral_distance(u,v,scale)+self.robust_log_distance(u,v,scale))/len(self.sub_scales)
                else:
                    sub+=(self.spectral_distance(u,v,sub_floor)+(1. if self.fine else .5)*(torch.log1p(u/sub_floor)-torch.log1p(v/sub_floor)).abs().mean())/len(self.sub_scales)
            env=0.
            for ms in (10,40):
                k=min(x.shape[-1],max(2,round(self.sr*ms/1000)))
                p=F.avg_pool1d(a.square(),k,k//2)
                q=F.avg_pool1d(b.square(),k,k//2)
                env+=(torch.log(p+1e-8)-torch.log(q+1e-8)).abs().mean()*.25
            total=.15*waveform+spectral+.5*sub+.3*coherence+.2*env
            self.last={k:v.detach() for k,v in dict(waveform=waveform,spectral=spectral,subband=sub,coherence=coherence,envelope=env).items()}
            if self.fine:
                peak,energy,attack=self.transient_loss(x,y,aa,bb)
                total=total+.35*peak+.35*energy+.25*attack+.5*sub
                self.last.update(peak=peak.detach(),short_energy=energy.detach(),attack=attack.detach())
            if self.robust:
                amplitude=self.amplitude_distance(x,y)
                total=total+amplitude
                self.last["absolute_event_amplitude"]=amplitude.detach()
            if self.micro:
                signed,width,shape,slope=self.microtransient_distance(x,y)
                total=total+.75*signed+.5*width+.5*shape+.25*slope
                self.last.update(signed_micropeak=signed.detach(),micro_width=width.detach(),micro_shape=shape.detach(),micro_slope=slope.detach())
            return total

def augment_stereo(x,y):
    """Same physically coherent channel swap and gain on both paired signals."""
    b=x.shape[0];flip=torch.rand(b,1,1,device=x.device)<.5
    gain=10**((torch.rand(b,1,1,device=x.device)*9-6)/20)
    return torch.where(flip,x.flip(1),x)*gain,torch.where(flip,y.flip(1),y)*gain
