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
