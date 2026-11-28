"""Held-out waveform metrics and streaming latent covariance diagnostics."""
from pathlib import Path
import numpy as np
from scipy.signal import welch

def db(v): return 10*np.log10(np.maximum(v,1e-12))

def corr(x):
    a,b=x.T
    a=a-a.mean();b=b-b.mean()
    return float(np.dot(a,b)/max(np.linalg.norm(a)*np.linalg.norm(b),1e-12))

def audio_metrics(x,y,sr):
    x=np.asarray(x,np.float64);y=np.asarray(y,np.float64)
    if x.shape!=y.shape or x.ndim!=2 or x.shape[1]!=2: raise ValueError("Expected aligned stereo")
    e=(x-y)**2
    px=(x*x).mean(axis=0);py=(y*y).mean(axis=0)
    f,p=welch(x,fs=sr,nperseg=min(1024,len(x)),axis=0)
    _,q=welch(y,fs=sr,nperseg=min(1024,len(y)),axis=0)
    # Ignore bins below 70 dB relative to the reference maximum; don't
    # let arbitrary numerical silence dominate. Report output energy too.
    mask=p>max(p.max()*1e-7,1e-12)
    spec=float(np.abs(db(p[mask])-db(q[mask])).mean()) if mask.any() else 0.
    bands=[]
    edges=[0,2000,5000,10000,16000,22000,sr/2]
    edges=sorted(set(min(sr/2,v) for v in edges))
    for lo,hi in zip(edges,edges[1:]):
        sel=(f>=lo)&((f<=hi) if hi==sr/2 else (f<hi))
        if sel.any():
            bands.append(dict(low_hz=lo,high_hz=hi,reference_db=float(db(p[sel].sum())),reconstruction_db=float(db(q[sel].sum())),difference_db=float(db(q[sel].sum())-db(p[sel].sum()))))
    # Short-time stereo trajectories: global ILD/correlation can hide
    # wandering left/right balance. Nonoverlapping 20 ms frames.
    k=max(1,round(sr*.02))
    n=len(x)//k
    local_ild=local_rms=local_corr=0.
    if n:
        a=x[:n*k].reshape(n,k,2);b=y[:n*k].reshape(n,k,2)
        pa=(a*a).mean(1);pb=(b*b).mean(1)
        active=pa.mean(1)>1e-6
        if active.any():
            local_ild=float(np.abs((db(pa[:,0]+1e-6)-db(pa[:,1]+1e-6))-(db(pb[:,0]+1e-6)-db(pb[:,1]+1e-6)))[active].mean())
            local_rms=float(np.abs(db(pa+1e-6)-db(pb+1e-6))[active].mean())
            def cc(v):
                v=v-v.mean(1,keepdims=True)
                return (v[:,:,0]*v[:,:,1]).mean(1)/np.sqrt(np.maximum((v*v).mean(1).prod(1),1e-12))
            local_corr=float(np.abs(cc(a)-cc(b))[active].mean())
    return dict(local_ild_error_db=local_ild,local_rms_error_db=local_rms,local_correlation_error=local_corr,snr_db=float(db(px.mean())-db(e.mean())),
        rms_error_db=float(db(py.mean())-db(px.mean())),
        ild_error_db=float(abs((db(px[0])-db(px[1]))-(db(py[0])-db(py[1])))),
        stereo_correlation_error=abs(corr(x)-corr(y)),spectral_log_error_db=spec,
        reference_peak=float(np.abs(x).max()),reconstruction_peak=float(np.abs(y).max()),bands=bands)

def latent_report(cache,m):
    holdout=set(m["holdout"]);d=m["dim"]
    result={}
    for name in ("train","holdout"):
        count=0;total=np.zeros(d);cross=np.zeros((d,d));delta=np.zeros(d);nd=0
        for row in m["entries"]:
            if (row["source"] in holdout)!=(name=="holdout"): continue
            x=np.asarray(np.load(Path(cache)/row["file"],mmap_mode="r"),np.float64)
            if x.shape!=(d,row["frames"]) or not np.isfinite(x).all(): raise ValueError("Invalid latent file "+row["file"])
            count+=x.shape[1];total+=x.sum(1);cross+=x@x.T
            delta+=(np.diff(x,axis=1)**2).sum(1);nd+=max(0,x.shape[1]-1)
        if not count: raise ValueError("Empty latent "+name)
        mean=total/count;cov=cross/count-np.outer(mean,mean)
        std=np.sqrt(np.maximum(np.diag(cov),0))
        eig=np.maximum(np.linalg.eigvalsh(cov),0)[::-1]
        p=eig/max(eig.sum(),1e-30);active=p>0
        rank=float(np.exp(-(p[active]*np.log(p[active])).sum())) if active.any() else 0.
        result[name]=dict(frames=count,mean=mean.tolist(),std=std.tolist(),eigenvalues=eig.tolist(),
            effective_rank=rank,adjacent_delta_rms=np.sqrt(delta/max(1,nd)).tolist())
    return result
