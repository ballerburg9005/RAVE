"""Cross-recording acoustic feature readout from frozen codec latents.
Ridge is an interpretability probe, not a new audio generator.
"""
import numpy as np
import torch
from pathlib import Path
from scipy import signal

def target_features(x,sr,hop):
    """One row per exact codec frame. No future data across frame boundaries."""
    n=x.shape[-1]//hop
    v=x[:,:n*hop].reshape(2,n,hop).transpose(1,2,0).astype(np.float64)
    floor=1e-10
    def db(p):return 10*np.log10(np.maximum(p,floor))
    p=np.mean(v*v,axis=1)
    columns={"L_rms_db":db(p[:,0]),"R_rms_db":db(p[:,1]),
             "ild_db":db(p[:,0])-db(p[:,1]),
             "mid_db":db(np.mean(((v[:,:,0]+v[:,:,1])*.5)**2,axis=1)),
             "side_db":db(np.mean(((v[:,:,0]-v[:,:,1])*.5)**2,axis=1))}
    centered=v-v.mean(1,keepdims=True)
    columns["stereo_correlation"]=np.mean(centered[:,:,0]*centered[:,:,1],axis=1)/np.sqrt(np.maximum(np.mean(centered**2,axis=1).prod(1),floor))
    z=np.fft.rfft(v*np.hanning(hop)[None,:,None],axis=1)
    f=np.fft.rfftfreq(hop,1/sr);q=np.abs(z)**2/hop**2
    edges=sorted(set(min(sr/2,k) for k in (0,250,1000,2000,4000,6000,12000,20000,24000)))
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(f>=lo)&((f<=hi) if hi==sr/2 else (f<hi))
        if not mask.any():continue
        band=q[:,mask].sum(axis=1)
        tag=f"{lo:g}_{hi:g}Hz"
        columns["energy_"+tag]=db(band.mean(1))
        columns["ild_"+tag]=db(band[:,0])-db(band[:,1])
        cross=(z[:,mask,0]*z[:,mask,1].conj()).sum(1)/hop**2
        cov=2*cross/(band.sum(1)+floor)
        columns["coherence_real_"+tag]=cov.real
        columns["coherence_imag_"+tag]=cov.imag
        mean=q[:,mask].mean((1,2))
        columns["flatness_"+tag]=np.exp(np.log(q[:,mask]+floor).mean((1,2)))/(mean+floor)
    return list(columns),np.column_stack(list(columns.values()))

def context_features(z):
    # Center frame and one neighbor on either side; keep tests in-distribution.
    return np.concatenate([z[:-2],z[1:-1],z[2:]],axis=1)

def collect(ae,cache,rows,seconds,per_source,seed,encode):
    from previews import choose_clips
    n=int(np.ceil(seconds*ae.sr/ae.hop))*ae.hop
    eligible=[r for r in rows if r["frames"]>=n]
    if not eligible:raise ValueError("No recordings long enough for feature probe")
    count=len({r["source"] for r in eligible})*per_source
    clips=choose_clips(cache,eligible,n,count,seed)
    xs=[];ys=[];base=[];groups=[]
    for audio,meta in clips:
        z=encode(ae,audio).T
        names,f=target_features(audio,ae.sr,ae.hop)
        if len(z)<3:continue
        xs.append(context_features(z));ys.append(f[1:-1])
        # Simple energy-only control: can the latent predict anything beyond
        # overall volume and channel balance? This is an oracle control using
        # the true source's energy, not a deployable baseline.
        base.append(context_features(f[:,:2]))
        groups.extend([meta["source"]]*len(xs[-1]))
    if not xs:raise ValueError("Probe needs at least three latent frames")
    return names,np.concatenate(xs),np.concatenate(ys),np.concatenate(base),np.asarray(groups)

def fit_readout(x,y,v,alpha=1.):
    mean=x.mean(0);std=np.maximum(x.std(0),1e-6)
    x=(x-mean)/std;v=(v-mean)/std
    ym=y.mean(0);center=y-ym
    coef=np.linalg.solve(x.T@x+alpha*np.eye(x.shape[1]),x.T@center)
    return v@coef+ym

def score(y,pred,train_mean):
    mse=np.mean((y-pred)**2,axis=0)
    base=np.mean((y-train_mean)**2,axis=0)
    centered=y-y.mean(0);p=pred-pred.mean(0)
    corr=np.mean(centered*p,axis=0)/np.sqrt(np.maximum(np.mean(centered**2,axis=0)*np.mean(p*p,axis=0),1e-20))
    return 1-mse/np.maximum(base,1e-12),corr,np.sqrt(mse)

def analyze(ae,cache,tr,va,seconds,per_source,seed,encode):
    names,x,y,base,g=collect(ae,cache,tr,seconds,per_source,seed+1,encode)
    _,v,w,vbase,vg=collect(ae,cache,va,seconds,per_source,seed+2,encode)
    if set(g)&set(vg):raise ValueError("Source leakage in latent probe")
    rng=np.random.default_rng(seed)
    # Destroy local alignment, preserving source-level marginal distribution.
    shuffled=x.copy()
    for name in np.unique(g):
        ix=np.flatnonzero(g==name);shuffled[ix]=x[rng.permutation(ix)]
    controls={"latent":fit_readout(x,y,v),"shuffled_latent":fit_readout(shuffled,y,v),
              "true_energy_control":fit_readout(base,y,vbase)}
    scores={k:score(w,p,y.mean(0)) for k,p in controls.items()}
    features={}
    for i,name in enumerate(names):
        features[name]={k:dict(r2_vs_train_mean=float(v[0][i]),correlation=float(v[1][i]),rmse=float(v[2][i])) for k,v in scores.items()}
    return dict(train_frames=len(x),holdout_frames=len(v),train_sources=len(set(g)),holdout_sources=len(set(vg)),
                feature_readout=features)
