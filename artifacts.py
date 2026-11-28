"""Source diagnostics and paired real-codec degradation; no pretrained restoration."""
import subprocess
import numpy as np
from scipy.signal import welch

def profile(x,sr):
    x=np.asarray(x,dtype=np.float32)
    n=min(x.shape[-1],sr*4)
    starts=np.linspace(0,x.shape[-1]-n,min(8,max(1,x.shape[-1]//max(1,n))),dtype=int)
    spectra=[]
    for start in starts:
        f,p=welch(x[:,start:start+n],fs=sr,nperseg=min(n,2048),axis=-1)
        spectra.append(p.mean(axis=0))
    p=np.mean(spectra,axis=0)
    total=p.sum()
    def edge(q):
        return float(f[min(len(f)-1,np.searchsorted(np.cumsum(p),total*q))]) if total>0 else None
    l,r=x
    le,re=np.mean(l*l,dtype=np.float64),np.mean(r*r,dtype=np.float64)
    corr=float(np.clip(np.mean(l*r,dtype=np.float64)/np.sqrt(le*re),-1,1)) if le*re>1e-20 else None
    bands={}
    limits=sorted(set(v for v in [0,1000,2000,4000,6000,8000,12000,16000,20000,sr/2] if v<=sr/2))
    for lo,hi in zip(limits,limits[1:]):
        mask=(f>=lo)&((f<=hi) if hi==sr/2 else (f<hi))
        bands[f"{lo:g}-{hi:g}"]=float(10*np.log10(max(p[mask].sum()/max(total,1e-30),1e-12)))
    return dict(rms_dbfs=float(10*np.log10(max((le+re)/2,1e-12))),
                peak=float(np.max(np.abs(x))),clip_fraction=float(np.mean(np.abs(x)>=.999)),
                stereo_correlation=corr,level_difference_db=float(10*np.log10(max(le,1e-12)/max(re,1e-12))),
                rolloff95_hz=edge(.95),rolloff99_hz=edge(.99),band_energy_relative_db=bands)

def opus_roundtrip(x,sr,kbps):
    """Ogg carries pre-skip/end trim; reject unexpectedly different lengths."""
    x=np.ascontiguousarray(x.T,dtype="<f4")
    encoded=subprocess.run(["ffmpeg","-nostdin","-v","error","-f","f32le","-ar",str(sr),
        "-ac","2","-i","pipe:0","-c:a","libopus","-b:a",f"{kbps}k","-vbr","on",
        "-application","audio","-f","ogg","pipe:1"],input=x.tobytes(),capture_output=True,check=True).stdout
    raw=subprocess.run(["ffmpeg","-nostdin","-v","error","-f","ogg","-i","pipe:0",
        "-ar",str(sr),"-ac","2","-f","f32le","pipe:1"],input=encoded,capture_output=True,check=True).stdout
    y=np.frombuffer(raw,dtype="<f4").reshape(-1,2).T.copy()
    if y.shape[-1]!=x.shape[0] or not np.isfinite(y).all():
        raise RuntimeError(f"Opus length/finite check failed: {y.shape[-1]} vs {x.shape[0]}")
    return y
