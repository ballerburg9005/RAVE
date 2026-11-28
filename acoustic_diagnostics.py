"""Paired acoustic forensics. Descriptive metrics, not an ASMR efficacy score."""
import numpy as np
from scipy import signal

EPS=1e-12
def db(x): return 10*np.log10(np.maximum(x,EPS))
def correlation(x,y):
    x=np.asarray(x,dtype=np.float64).ravel();y=np.asarray(y,dtype=np.float64).ravel()
    x=x-x.mean();y=y-y.mean()
    return float(np.dot(x,y)/max(np.linalg.norm(x)*np.linalg.norm(y),EPS))

def frames(x,n,hop):
    if len(x)<n: x=np.pad(x,((0,n-len(x)),(0,0)))
    return np.lib.stride_tricks.sliding_window_view(x,n,axis=0)[::hop].transpose(0,2,1)

def spectrum(x,sr):
    n=512*sr//12000
    a=frames(x,n,n//4)*np.hanning(n)[None,:,None]
    return np.fft.rfft(a,axis=1),np.fft.rfftfreq(n,1/sr)

def stereo_cues(z):
    # Local complex cross-spectrum, smoothed across five frames.
    from scipy.ndimage import uniform_filter1d
    p=uniform_filter1d(np.abs(z)**2,5,axis=0,mode="nearest")
    c=z[:,:,0]*z[:,:,1].conj()
    c=uniform_filter1d(c.real,5,axis=0,mode="nearest")+1j*uniform_filter1d(c.imag,5,axis=0,mode="nearest")
    total=p.sum(-1)
    return p,2*c/(total+EPS)

def grid_energy(x,hop):
    # A decoder-stride-locked envelope is different from ordinary noise.
    # Fold squared first differences by sample index modulo codec hop; compare
    # with the reference using the same alignment. Diagnostic, not proof.
    if hop<2 or len(x)<hop*4:return 0.
    v=np.diff(x,axis=0,prepend=x[:1])**2
    n=len(v)//hop
    fold=v[:n*hop].reshape(n,hop,2).mean(0)
    return float(np.mean(np.var(fold,axis=0)/(np.mean(fold,axis=0)**2+EPS)))

def lag_metric(x,y,sr):
    # Restrict to +/- 10 ms. No alignment correction to other metrics.
    out=[]
    lim=round(sr*.01)
    for i in range(2):
        a=x[:,i]-x[:,i].mean();b=y[:,i]-y[:,i].mean()
        c=signal.correlate(b,a,method="fft");mid=len(a)-1
        v=c[mid-lim:mid+lim+1] if mid>=lim else c
        idx=int(np.argmax(np.abs(v)))
        lag=idx-(lim if mid>=lim else mid)
        out.append(dict(lag_samples=lag,lag_ms=lag*1000/sr,correlation=float(v[idx]/max(np.linalg.norm(a)*np.linalg.norm(b),EPS))))
    return out

def diagnose_pair(x,y,sr,hop):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=2 or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected finite aligned stereo audio")
    z,f=spectrum(x,sr);w,_=spectrum(y,sr)
    p,c=stereo_cues(z);q,d=stereo_cues(w)
    weight=p.sum(-1);active=weight>max(float(weight.max())*1e-6,EPS)
    def weighted(v):
        return float(np.sum(v*weight*active)/max(np.sum(weight*active),EPS))
    bands=[]
    edges=sorted(set([min(sr/2,v) for v in (0,250,1000,2000,4000,6000,10000,16000,22000,sr/2)]))
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(f>=lo)&((f<=hi) if hi==sr/2 else (f<hi))
        if not mask.any():continue
        a=p[:,mask];b=q[:,mask];aw=a.sum(-1);bw=b.sum(-1)
        energy_a=a.sum((0,1));energy_b=b.sum((0,1))
        bandweight=aw
        coherence=float(np.sum(np.abs(c[:,mask]-d[:,mask])*bandweight)/max(bandweight.sum(),EPS))
        # Flatness: noise-like versus tonal texture, independently of gain.
        def flat(v):
            mean=v.mean(axis=0)
            return float(np.mean(np.exp(np.log(mean+EPS).mean(axis=0))/(mean.mean(axis=0)+EPS)))
        bands.append(dict(low_hz=lo,high_hz=hi,reference_energy_db=db(energy_a).tolist(),
             reconstruction_energy_db=db(energy_b).tolist(),energy_error_db=(db(energy_b)-db(energy_a)).tolist(),
             envelope_correlation=correlation(db(aw.sum(1)),db(bw.sum(1))),
             coherence_error=coherence,reference_flatness=flat(a),reconstruction_flatness=flat(b)))
    k=max(2,round(.02*sr));a=frames(x,k,k);b=frames(y,k,k)
    pa=(a*a).mean(1);pb=(b*b).mean(1)
    lref=db(pa+1e-8);lrec=db(pb+1e-8)
    # 100 ms exported trajectories retain time-varying balance and envelope.
    stride=5;trajectory=[]
    for i in range(0,len(pa),stride):
        aa=pa[i:i+stride].mean(0);bb=pb[i:i+stride].mean(0)
        trajectory.append([round(i*k/sr,3),*map(float,db(aa)),*map(float,db(bb))])
    gx,gy=grid_energy(x,hop),grid_energy(y,hop)
    return dict(summary=dict(envelope_correlation=correlation(lref,lrec),
        fine_structure_correlation=correlation(x,y),coherence_error=weighted(np.abs(c-d)),
        excess_grid_modulation_db=float(db(gy+1e-8)-db(gx+1e-8)),
        reference_grid_modulation=gx,reconstruction_grid_modulation=gy,
        reference_above_full_scale_fraction=float(np.mean(np.abs(x)>1)),
        reconstruction_above_full_scale_fraction=float(np.mean(np.abs(y)>1)),
        reference_rms_dbfs=db((x*x).mean(0)).tolist(),reconstruction_rms_dbfs=db((y*y).mean(0)).tolist()),
        lag=lag_metric(x,y,sr),bands=bands,trajectory_columns=["seconds","reference_L_dbfs","reference_R_dbfs","reconstruction_L_dbfs","reconstruction_R_dbfs"],
        trajectory_100ms=trajectory)


def event_evidence(x,y,sr):
    """Local error evidence and counterfactual corrections on aligned pairs.
    Correction parameters fitted on alternating 0.5s blocks and scored on
    disjoint blocks. This is diagnostic, never modifies published WAVs."""
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    n=len(x);block=max(1,round(.5*sr))
    train=(np.arange(n)//block)%2==0
    test=~train
    if test.sum()<block//2: return {}
    def err(a,b,mask):return float(np.mean((a[mask]-b[mask])**2))
    refp=float(np.mean(x[test]**2))
    original=err(x,y,test)
    # Common fixed delay search, fitted only on train indices away from
    # block edges, evaluated on held-out blocks with the same valid mask.
    lim=round(.005*sr)
    idx=np.arange(lim,n-lim)
    fit=idx[train[idx] & ((idx%block)>=lim) & ((idx%block)<block-lim)]
    held=idx[test[idx] & ((idx%block)>=lim) & ((idx%block)<block-lim)]
    if not len(fit) or not len(held): return {}
    fit=fit[::max(1,len(fit)//16000)]
    lag_candidates=[]
    for lag in range(-lim,lim+1):
        a=x[fit];b=y[fit+lag]
        g=float(np.sum(a*b)/max(np.sum(b*b),EPS))
        g=float(np.clip(g,0.,4.))
        loss=float(np.mean((a-g*b)**2))
        lag_candidates.append((loss,abs(lag),lag,g))
    _,_,lag,g=min(lag_candidates)
    baseline=float(np.mean((x[held]-y[held])**2))
    ga=np.sum(x[fit]*y[fit],axis=0)/np.maximum(np.sum(y[fit]**2,axis=0),EPS)
    ga=np.clip(ga,0.,4.)
    gainerr=float(np.mean((x[held]-y[held]*ga)**2))
    delayerr=float(np.mean((x[held]-y[held+lag]*g)**2))
    # Ideal stationary EQ estimate via overlapping STFT; fit each band/channel
    # using reference and output power on alternating time blocks, not phase.
    fft=512*sr//12000;step=fft//4
    f,tt,z=signal.stft(x.T,fs=sr,nperseg=fft,noverlap=fft-step)
    _,_,w=signal.stft(y.T,fs=sr,nperseg=fft,noverlap=fft-step)
    tr=(np.floor(tt/.5).astype(int)%2==0)&(np.mod(tt,.5)>.05)&(np.mod(tt,.5)<.45)
    va=(np.floor(tt/.5).astype(int)%2==1)&(np.mod(tt,.5)>.05)&(np.mod(tt,.5)<.45)
    eq_error=None;spec={}
    if tr.any() and va.any():
        pa=np.mean(np.abs(z[:,:,tr])**2,axis=2);pb=np.mean(np.abs(w[:,:,tr])**2,axis=2)
        from scipy.ndimage import gaussian_filter1d
        # Smooth across bins so the correction cannot memorize narrow details.
        gain=np.sqrt((gaussian_filter1d(pa,2,axis=1)+1e-12)/(gaussian_filter1d(pb,2,axis=1)+1e-12))
        gain=np.clip(gain,.25,4.)
        before=float(np.mean(np.abs(z[:,:,va]-w[:,:,va])**2))
        after=float(np.mean(np.abs(z[:,:,va]-w[:,:,va]*gain[:,:,None])**2))
        spec=dict(before_complex_stft_mse=before,after_eq_complex_stft_mse=after,
                  improvement_db=float(db(before)-db(after)))
    # Track isolated source events with per-band energy and spatial changes
    # on a 50 ms grid. Export a compact table for reasoning over sequences.
    k=max(1,round(.05*sr));m=n//k
    if m<2:return {}
    a=x[:m*k].reshape(m,k,2);b=y[:m*k].reshape(m,k,2)
    freq=np.fft.rfftfreq(k,1/sr)
    window=np.hanning(k)[None,:,None]
    pa=np.abs(np.fft.rfft(a*window,axis=1))**2/k**2
    pb=np.abs(np.fft.rfft(b*window,axis=1))**2/k**2
    edges=sorted(set(min(sr/2,v) for v in (0,250,1000,2000,4000,6000,12000,20000,24000)))
    bands=[];ra=[];rb=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(freq>=lo)&((freq<=hi) if hi==sr/2 else (freq<hi))
        if not mask.any():continue
        bands.append(f"{lo:g}-{hi:g}Hz")
        ra.append(pa[:,mask].sum((1,2)));rb.append(pb[:,mask].sum((1,2)))
    ra=np.array(ra).T;rb=np.array(rb).T
    A=db(ra+1e-10);B=db(rb+1e-10)
    ild_a=db(np.mean(a*a,1)+1e-8);ild_b=db(np.mean(b*b,1)+1e-8)
    ild_a=ild_a[:,0]-ild_a[:,1];ild_b=ild_b[:,0]-ild_b[:,1]
    # Only rank bands within 50 dB of their own reference peak.
    active=A>np.max(A,axis=0)[None]-50
    deficit=np.where(active,np.maximum(A-B,0),0)
    excess=np.where(active,np.maximum(B-A,0),0)
    onset=np.maximum(np.diff(A,axis=0,prepend=A[:1]),0)
    candidates=[]
    for i in range(m):
        score=max(float(deficit[i].max()),float(excess[i].max()),abs(float(ild_a[i]-ild_b[i])))
        candidates.append((score,i))
    worst=[];used=[]
    for _,i in sorted(candidates,reverse=True):
        if any(abs(i-j)<4 for j in used):continue
        used.append(i)
        worst.append(dict(time_seconds=round(i*k/sr,3),reference_band_db=A[i].round(2).tolist(),
            reconstruction_band_db=B[i].round(2).tolist(),reference_onset_db=onset[i].round(2).tolist(),
            reference_ild_db=float(ild_a[i]),reconstruction_ild_db=float(ild_b[i])))
        if len(worst)>=8:break
    return dict(counterfactual=dict(test_waveform_error_db=float(db(baseline)-db(refp)),
                per_channel_gain=ga.tolist(),gain_only_improvement_db=float(db(baseline)-db(gainerr)),
                common_delay_samples=lag,common_delay_ms=lag*1000/sr,common_delay_gain=g,
                delay_plus_gain_improvement_db=float(db(baseline)-db(delayerr)),stationary_eq=spec),
                local_event_map=dict(band_order=bands,interval_seconds=k/sr,
                reference_band_db=A.round(1).tolist(),reconstruction_band_db=B.round(1).tolist(),
                reference_ild_db=ild_a.round(1).tolist(),reconstruction_ild_db=ild_b.round(1).tolist(),
                largest_discrepancies=worst))
