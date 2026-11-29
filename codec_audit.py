"""Interventional codec audit: isolate learned encoder, decoder and signal path.
No trained external models; no subjective quality claims. All reports numerical.
"""
import math
import numpy as np
import torch
from scipy import signal
from codec import AudioLoss, SpatialLoss
from acoustic_diagnostics import diagnose_pair, db

def power(x): return float(np.mean(np.asarray(x,np.float64)**2))
def error_db(x,y): return float(db(power(x-y))-db(power(x)))
def stereo_np(x): return x[0].detach().float().cpu().numpy().T

def fingerprint(x,y,sr,hop):
    """Structured evidence: filterbank transfer, coherent vs incoherent error,
    temporal modulation, and grid-aligned residual energy. No waveform upload."""
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    edges=sorted(set(min(sr/2,v) for v in (0,125,250,500,1000,2000,3000,4000,5000,6000,8000,12000,16000,20000,24000)))
    out={}
    for lo,hi in zip(edges[:-1],edges[1:]):
        if hi<=lo: continue
        if lo==0: sos=signal.butter(3,hi,fs=sr,btype="lowpass",output="sos") if hi<sr/2 else None
        elif hi==sr/2: sos=signal.butter(3,lo,fs=sr,btype="highpass",output="sos")
        else: sos=signal.butter(3,[lo,hi],fs=sr,btype="bandpass",output="sos")
        a=signal.sosfilt(sos,x,axis=0) if sos is not None else x
        b=signal.sosfilt(sos,y,axis=0) if sos is not None else y
        # Drop filter startup, except in very short tests.
        trim=min(len(a)//8,round(sr*.05));a=a[trim:];b=b[trim:]
        pa=np.mean(a*a,axis=0);pb=np.mean(b*b,axis=0)
        cross=np.mean(a*b,axis=0)
        gain=cross/np.maximum(pa,1e-12)
        orth=b-a*gain
        # Least-squares projection: distinguish lost coherent structure from
        # newly introduced or phase-shifted structure, not proof of noise.
        n=max(1,round(sr*.02));m=len(a)//n
        modulation={}
        if m>=8:
            aa=np.mean(a[:m*n].reshape(m,n,2)**2,axis=(1,2))
            bb=np.mean(b[:m*n].reshape(m,n,2)**2,axis=(1,2))
            ea=db(aa+1e-10);eb=db(bb+1e-10)
            for low,high in ((.5,2),(2,8),(8,20)):
                f,p=signal.periodogram(ea,fs=sr/n);_,q=signal.periodogram(eb,fs=sr/n)
                mask=(f>=low)&(f<high)
                if mask.any(): modulation[f"{low:g}-{high:g}Hz"]=float(db(q[mask].sum())-db(p[mask].sum()))
        out[f"{lo:g}-{hi:g}Hz"]=dict(reference_dbfs=db(pa).tolist(),output_dbfs=db(pb).tolist(),
            energy_gain_db=(db(pb)-db(pa)).tolist(),coherent_gain=gain.tolist(),
            orthogonal_output_fraction=(np.mean(orth**2,axis=0)/np.maximum(pb,1e-12)).tolist(),
            signed_correlation=(cross/np.sqrt(np.maximum(pa*pb,1e-24))).tolist(),
            modulation_gain_db=modulation)
    # Waveform residual locked to architectural strides, normalized against
    # cyclic energy of the source. Distinct from ordinary spectral flatness.
    grid={}
    for period in sorted(set([16,32,64,128,256,hop])):
        if len(x)<period*8: continue
        def phase_profile(v):
            k=len(v)//period
            d=np.diff(v,axis=0,prepend=v[:1])[:k*period]
            return np.mean(d.reshape(k,period,2)**2,axis=0)
        a,b=phase_profile(x),phase_profile(y)
        def strength(v):return float(np.mean(np.var(v,axis=0)/np.maximum(np.mean(v,axis=0)**2,1e-24)))
        aa,bb=strength(a),strength(b)
        grid[str(period)]=dict(source=aa,output=bb,excess_db=float(db(bb+1e-10)-db(aa+1e-10)))
    return dict(bands=out,stride_periods_samples=grid)

def microtransient_metrics(x,y,sr):
    """Measure signed, sparse waveform peaks; do not reward arbitrary clicks.

    Candidates exceed both local 20 ms RMS and a common source RMS floor.
    Match to generated extrema within 0.25 ms, reporting timing, sign, width
    and missing/extra events independently for both ears. Descriptive only.
    """
    from scipy.ndimage import uniform_filter1d
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    floor=max(float(np.sqrt(np.mean(x*x)))*2,1e-5)
    distance=max(1,round(.001*sr));tol=max(1,round(.00025*sr))
    def events(v):
        rms=np.sqrt(np.maximum(uniform_filter1d(v*v,size=max(1,round(.02*sr)),mode="nearest"),1e-12))
        p,_=signal.find_peaks(np.abs(v),height=np.maximum(5*rms,floor),distance=distance)
        return p
    def width(v,i):
        threshold=.5*abs(v[i]);sign=1 if v[i]>=0 else -1
        lo=hi=i
        while lo>0 and sign*v[lo-1]>=threshold:lo-=1
        while hi+1<len(v) and sign*v[hi+1]>=threshold:hi+=1
        return (hi-lo+1)*1000/sr
    def med(v):return float(np.median(v)) if v else None
    result=[]
    for ear in range(x.shape[1]):
        a,b=x[:,ear],y[:,ear];pa,pb=events(a),events(b)
        gains=[];widths=[];width_errors=[];times=[];signs=[];used=set()
        for i in pa:
            candidates=np.flatnonzero(np.abs(pb-i)<=tol)
            candidates=[int(k) for k in candidates if int(k) not in used]
            if not candidates:continue
            k=min(candidates,key=lambda j:abs(int(pb[j])-int(i)))
            used.add(k);j=int(pb[k])
            gains.append(float(20*np.log10((abs(b[j])+1e-8)/(abs(a[i])+1e-8))))
            w=width(a,i);widths.append(w);width_errors.append(abs(width(b,j)-w))
            times.append(abs(j-i)*1000/sr);signs.append(bool(a[i]*b[j]>0))
        original_widths=[width(a,i) for i in pa]
        result.append(dict(reference_events=int(len(pa)),reconstruction_events=int(len(pb)),
            matched_events=len(used),missing_events=int(len(pa)-len(used)),extra_events=int(len(pb)-len(used)),
            reference_positive_fraction=float((a[pa]>0).mean()) if len(pa) else None,
            reconstruction_positive_fraction=float((b[pb]>0).mean()) if len(pb) else None,
            reference_sub_half_ms_events=int(sum(w<=.5 for w in original_widths)),
            median_reference_width_ms=med(original_widths),median_matched_width_error_ms=med(width_errors),
            median_peak_gain_db=med(gains),median_absolute_peak_error_db=med([abs(v) for v in gains]),
            median_timing_error_ms=med(times),polarity_agreement=float(np.mean(signs)) if signs else None))
    return result


def transient_fingerprint(x,y,sr):
    """Paired short-event evidence; no semantic action labels or phase match required."""
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    out={}
    bands=[("fullband",None)]
    edges=sorted(set(min(sr/2,v) for v in (0,500,2000,6000,12000,18000,24000)))
    for lo,hi in zip(edges[:-1],edges[1:]):
        if lo==0 and hi==sr/2:continue
        if lo==0:sos=signal.butter(3,hi,fs=sr,btype="lowpass",output="sos")
        elif hi==sr/2:sos=signal.butter(3,lo,fs=sr,btype="highpass",output="sos")
        else:sos=signal.butter(3,[lo,hi],fs=sr,btype="bandpass",output="sos")
        bands.append((f"{lo:g}-{hi:g}Hz",sos))
    for name,sos in bands:
        a=signal.sosfilt(sos,x,axis=0) if sos is not None else x
        b=signal.sosfilt(sos,y,axis=0) if sos is not None else y
        trim=min(len(a)//8,round(sr*.02));a=a[trim:];b=b[trim:]
        for ms in (1,2,5,10,20):
            n=max(1,round(sr*ms/1000));m=len(a)//n
            if m<3:continue
            aa=a[:m*n].reshape(m,n,2);bb=b[:m*n].reshape(m,n,2)
            ap=np.max(np.abs(aa),axis=1);bp=np.max(np.abs(bb),axis=1)
            ae=np.mean(aa*aa,axis=1);be=np.mean(bb*bb,axis=1)
            ad=np.diff(db(ae+1e-12),axis=0);bd=np.diff(db(be+1e-12),axis=0)
            peak_gain=20*np.log10((bp+1e-6)/(ap+1e-6))
            # Rank reference events within each band/channel; score matched
            # windows, not independently chosen peaks in the generated signal.
            active=(ap>=np.quantile(ap,.9,axis=0))&(ap>1e-6)
            onset=(ad>=np.quantile(ad,.9,axis=0))&(ad>1.)&(ap[1:]>1e-6)
            out[f"{name}/{ms}ms"]=dict(
                peak_gain_db=[float(np.median(peak_gain[active[:,i],i])) if active[:,i].any() else None for i in range(2)],
                peak_count=active.sum(0).tolist(),
                attack_error_db=[float(np.mean(np.abs(ad[onset[:,i],i]-bd[onset[:,i],i]))) if onset[:,i].any() else None for i in range(2)],
                onset_count=onset.sum(0).tolist(),
                energy_error_db=np.mean(np.abs(db(ae+1e-12)-db(be+1e-12)),axis=0).tolist())
    return out


def measure(x,y,sr,hop):
    summary=diagnose_pair(x,y,sr,hop)["summary"]
    return dict(relative_error_db=error_db(x,y),**summary)

def valid_region(ae,n):
    margin=getattr(ae,"valid_margin",0)
    if margin and n>=2*margin+ae.sr//4:return slice(margin,n-margin),margin
    return slice(None),0

@torch.no_grad()
def quick_probe(ae,x):
    """Real held-out interventions with valid-center measurement for HQ.
    Noise-free comparisons isolate deterministic equivariance rather than
    penalizing a stochastic realization for changing its excitation seed."""
    sr,hop=ae.sr,ae.hop
    x=x.detach().float()
    region,margin=valid_region(ae,x.shape[-1])
    hq=hasattr(ae.decoder,"noise")
    bootstrap=bool(getattr(ae,"structure_only",False))
    def actual_decode(z):return ae.decode(z,noise=not bootstrap) if hq else ae.decode(z)
    def array(z):return stereo_np(z)[region]
    def structural_decode(z):return ae.decode(z,noise=False) if hq else ae.decode(z)
    mu,logvar=ae.distribution(x)
    rec=actual_decode(mu)
    src=array(x);base=array(rec)
    deterministic=structural_decode(mu)
    structural=array(deterministic)
    rng=torch.Generator(device=x.device).manual_seed(917)
    eps=torch.randn(mu.shape,device=x.device,generator=rng)
    sampled=actual_decode(mu+eps*torch.exp(.5*logvar))
    zero=actual_decode(torch.zeros_like(mu))
    swapped=structural_decode(ae.encode(x.flip(1))).flip(1)
    quieter=structural_decode(ae.encode(x*.25))*4
    k=hop//2
    shifted=torch.zeros_like(x);shifted[...,k:]=x[...,:-k]
    shifted=structural_decode(ae.encode(shifted))
    crop=max(margin,min(hop*8,(x.shape[-1]-k)//4))
    a=stereo_np(deterministic)[crop:x.shape[-1]-k-crop]
    b=stereo_np(shifted)[k+crop:x.shape[-1]-crop]
    pq=ae.pqmf.inverse(ae.pqmf(x))
    q=array(pq)
    latent_margin=margin//hop
    m=mu[...,latent_margin:mu.shape[-1]-latent_margin] if latent_margin else mu
    v=logvar[...,latent_margin:logvar.shape[-1]-latent_margin] if latent_margin else logvar
    result=dict(structure_only=bootstrap,valid_center_samples=len(src),excluded_edge_samples_per_side=margin,
        full_valid_context=not hq or bool(margin),equivariance_noise_disabled=hq,
        latent=dict(mean_rms=float(m.square().mean().sqrt()),posterior_std_mean=float(torch.exp(.5*v).mean()),
        posterior_std_per_dim=torch.exp(.5*v).mean((0,2)).cpu().tolist(),
        temporal_std_per_dim=m.std(dim=-1,unbiased=False).mean(0).cpu().tolist()),
        original=measure(src,base,sr,hop),posterior_sample=measure(src,array(sampled),sr,hop),
        zero_latent_dbfs=float(db(power(array(zero)))),
        pqmf_roundtrip_error_db=error_db(src,q),
        swap_equivariance_error_db=error_db(structural,array(swapped)),
        quarter_gain_equivariance_error_db=error_db(structural,array(quieter)),
        fractional_hop_equivariance_error_db=error_db(a,b) if len(a) and len(a)==len(b) else None,
        frequency_fingerprint=fingerprint(src,base,sr,hop),transient_fingerprint=transient_fingerprint(src,base,sr))
    if hq:
        difference=base-structural
        result["noise_branch"]=dict(enabled=not bootstrap,without_noise=measure(src,structural,sr,hop),
            noise_component_dbfs=db(np.mean(difference.astype(np.float64)**2,axis=0)).tolist(),
            noise_fraction_of_output_power=(np.mean(difference.astype(np.float64)**2,axis=0)/np.maximum(np.mean(base.astype(np.float64)**2,axis=0),1e-12)).tolist(),
            noise_off_fingerprint=fingerprint(src,structural,sr,hop))
    return result

def latent_oracle(ae,x,steps=60,spatial_weight=None):
    """Optimize only an individual latent with frozen model parameters.
    Best unregularized reconstruction is an optimistic local bound, not
    a valid prior sample. No model update, no persistent latent modifications."""
    x=x.detach().float()
    from hq_codec import HQCodec,HQAudioLoss
    hq=isinstance(ae,HQCodec)
    lossfn=(HQAudioLoss(ae) if hq else AudioLoss(ae.sr)).to(x.device)
    weight=(0. if hq else .25) if spatial_weight is None else spatial_weight
    spatial=SpatialLoss(ae.sr).to(x.device)
    bootstrap=bool(getattr(ae,"structure_only",False))
    def dec(z):return ae.decode(z,noise=not bootstrap) if hq else ae.decode(z)
    def objective(y):
        if not weight:return lossfn(x,y)
        xx,yy=(lossfn.crop(x),lossfn.crop(y)) if hq else (x,y)
        sp,_=spatial(xx,yy)
        return lossfn(x,y)+weight*sp
    with torch.no_grad():
        mu=ae.encode(x);initial=dec(mu)
        first=float(objective(initial))
    z=mu.detach().clone().requires_grad_(True)
    opt=torch.optim.Adam([z],lr=.03)
    best=first;best_z=mu.clone();history=[first]
    for i in range(steps):
        opt.zero_grad(set_to_none=True)
        value=objective(dec(z))
        if not torch.isfinite(value): break
        grad,=torch.autograd.grad(value,z)
        if not torch.isfinite(grad).all():break
        z.grad=grad
        opt.step()
        with torch.no_grad():
            val=float(objective(dec(z)))
            if math.isfinite(val) and val<best:best=val;best_z=z.detach().clone()
        if (i+1)%10==0 or i+1==steps:history.append(best)
    with torch.no_grad():
        final=dec(best_z)
    region,margin=valid_region(ae,x.shape[-1])
    src=stereo_np(x)[region];a=stereo_np(initial)[region];b=stereo_np(final)[region]
    return dict(objective_family="hq" if hq else "legacy",spatial_weight=weight,valid_center_samples=len(src),excluded_edge_samples_per_side=margin,initial_objective=first,best_objective=best,relative_improvement=(first-best)/max(first,1e-12),
        best_objective_history=history,latent_delta_rms=float((best_z-mu).square().mean().sqrt()),
        initial=measure(src,a,ae.sr,ae.hop),optimized=measure(src,b,ae.sr,ae.hop),
        initial_fingerprint=fingerprint(src,a,ae.sr,ae.hop),optimized_fingerprint=fingerprint(src,b,ae.sr,ae.hop))

@torch.no_grad()
def synthetic_suite(ae):
    """Known band-limited noise, amplitude and stereo relations. OOD stress
    probes, not performance estimates for the real ASMR distribution."""
    sr,hop=ae.sr,ae.hop
    margin=getattr(ae,"valid_margin",0)
    n=math.ceil((2*sr+2*margin)/hop)*hop
    rng=np.random.default_rng(7182);t=np.arange(n)/sr
    noise=rng.normal(size=n);out={}
    device=next(ae.parameters()).device
    for lo,hi in ((100,500),(1000,2000),(3000,5000),(6000,10000),(12000,18000),(18000,22000)):
        if hi>=sr/2:continue
        v=signal.sosfilt(signal.butter(4,[lo,hi],fs=sr,btype="bandpass",output="sos"),noise)
        v=v/max(np.sqrt(np.mean(v*v)),1e-12)*.025
        env=.15+.85*(.5+.5*np.sin(2*np.pi*2*t))
        v=v*env
        delay=max(1,round(sr*.0004))
        stereo=np.stack([v,np.r_[np.zeros(delay),v[:-delay]]*.5],axis=0).astype(np.float32)
        x=torch.from_numpy(stereo[None]).to(device)
        z=ae.encode(x)
        y=ae.decode(z,noise=not getattr(ae,"structure_only",False)) if hasattr(ae.decoder,"noise") else ae.decode(z)
        region,_=valid_region(ae,n)
        a=stereo.T[region];b=stereo_np(y)[region]
        out[f"noise_{lo}_{hi}Hz"]=dict(metrics=measure(a,b,sr,hop),fingerprint=fingerprint(a,b,sr,hop))
    return out
