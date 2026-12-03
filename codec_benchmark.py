"""Fixed held-out codec benchmark, paired signals only, no pretrained model.

Compare exact checkpoint snapshots on identical unseen PCM excerpts. Numeric
reports are suitable for the training-report branch; no audio is exported.
All metrics are descriptive, not a claim about ASMR effectiveness or a
prediction of final quality. No EQ, denoising or gain matching is applied.
"""
import argparse
import math
import random
import time
from pathlib import Path

import numpy as np
from scipy import signal, ndimage
import torch

BANDS=(0,250,1000,2000,4000,6000,8000,12000,16000,20000,24000)
EPS=1e-20

def db(v):
    return 10*np.log10(np.maximum(v,EPS))

def ratio(a,b):
    return float(db(a)-db(b))

def stft(x,n,sr):
    return signal.stft(x.T,fs=sr,nperseg=n,noverlap=3*n//4,
                       boundary=None,padded=False)[2]

def band_metrics(x,y,sr=48000):
    """Three resolutions: narrow resonances, speech spectral structure, attacks."""
    result={}
    for n in (256,1024,4096):
        a,b=stft(x,n,sr),stft(y,n,sr)
        p,q=np.abs(a)**2,np.abs(b)**2
        f=np.fft.rfftfreq(n,1/sr)
        for lo,hi in zip(BANDS[:-1],BANDS[1:]):
            mask=(f>=lo)&(f<(hi if hi<sr/2 else hi+1))
            if not mask.any():continue
            u,v=p[:,mask],q[:,mask]
            pa,pb=u.sum(1),v.sum(1)
            peak=float(pa.max())
            if peak<1e-14:continue
            floor=max(peak*1e-5,EPS)
            active=pa>floor
            if not active.any():continue
            # Local errors on reference-active time/ear cells; do not let
            # long silences or low-band power hide missing upper bands.
            delta=db(pb+floor)-db(pa+floor)
            row={"energy_gain_db":ratio(v.sum(),u.sum()),
                 "active_abs_energy_error_db":float(np.abs(delta[active]).mean()),
                 "active_missing_energy_fraction":float(np.mean(delta[active]<-6)),
                 "active_excess_energy_fraction":float(np.mean(delta[active]>6)),
                 "complex_error_db":ratio((np.abs(a[:,mask]-b[:,mask])**2).sum(),
                                           (np.abs(a[:,mask])**2).sum())}
            # Actual narrow spectral peaks, not merely high-frequency energy.
            # Measure candidate level within one bin of a prominent local
            # reference maximum; separately check new candidate peaks.
            if n==4096:
                def peaks(z):
                    peak=(z==ndimage.maximum_filter1d(z,3,axis=1))
                    baseline=ndimage.uniform_filter1d(z,15,axis=1)
                    return peak&(z>4*np.maximum(baseline,EPS))&(z>np.max(u,axis=1,keepdims=True)*1e-4)&(z>floor/15)
                ref_peak=peaks(u);rec_peak=peaks(v)
                if ref_peak.any():
                    nearby=ndimage.maximum_filter1d(v,3,axis=1)
                    loss=db(nearby+EPS)-db(u+EPS)
                    row["reference_peak_count"]=int(ref_peak.sum())
                    row["peak_median_gain_db"]=float(np.median(loss[ref_peak]))
                    row["peak_missing_fraction"]=float(np.mean(loss[ref_peak]<-6))
                if rec_peak.any():
                    nearby=ndimage.maximum_filter1d(u,3,axis=1)
                    row["extra_peak_fraction"]=float(np.mean((db(v+EPS)-db(nearby+EPS))[rec_peak]>6))
            result[f"fft{n}_{lo}_{hi}"]=row
    return result

def transients(x,y,sr=48000):
    out={}
    for ms in (.25,1,5,20):
        k=round(sr*ms/1000);n=len(x)//k
        a=x[:n*k].reshape(n,k,2);b=y[:n*k].reshape(n,k,2)
        peak=np.max(np.abs(a),axis=1);rec=np.max(np.abs(b),axis=1)
        rms=np.sqrt(np.mean(a*a,axis=1)+EPS);rr=np.sqrt(np.mean(b*b,axis=1)+EPS)
        # Select by reference crest and absolute level, never output.
        active=rms>max(float(rms.max())*1e-3,1e-7)
        events=active&(peak/rms>3)
        if events.any():
            out[str(ms)]={"event_count":int(events.sum()),
                          "peak_error_db":float(np.median(np.abs(20*np.log10((rec[events]+1e-9)/(peak[events]+1e-9))))),
                          "crest_error_db":float(np.median(np.abs(20*np.log10((rec[events]/rr[events]+1e-9)/(peak[events]/rms[events]+1e-9)))))}
    return out

def summarize(rows):
    if isinstance(rows[0],dict):
        keys=sorted(set().union(*(r.keys() for r in rows)))
        return {k:summarize([r[k] for r in rows if k in r]) for k in keys}
    return float(np.median(rows))

def main():
    import asmr
    from evaluation import audio_metrics
    from acoustic_diagnostics import diagnose_pair
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("output");p.add_argument("checkpoints",nargs="+")
    p.add_argument("--clips",type=int,default=8);p.add_argument("--seconds",type=float,default=12)
    p.add_argument("--seed",type=int,default=2718);p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if a.clips<1 or a.seconds<2:p.error("Positive clip count and >=2 seconds required")
    m,fp=asmr.manifest(a.cache,"pcm-v1")
    if m["sample_rate"]!=48000:raise ValueError("Benchmark requires 48 kHz PCM")
    infos=[];holdout=None
    for path in a.checkpoints:
        digest=asmr.file_hash(path)
        ck=torch.load(path,map_location="cpu",weights_only=True)
        if ck.get("cache")!=fp or ck["config"]["sr"]!=48000:raise ValueError("Checkpoint/cache mismatch")
        h=set(ck["holdout"]);holdout=h if holdout is None else holdout&h
        infos.append((path,digest,ck["step"]))
        del ck
    # Same content, same crop across all codec geometries. Pad each excerpt
    # by 2 s on both ends to exclude boundary transients.
    n=math.ceil((a.seconds+4)*48000/2048)*2048
    eligible=[r for r in m["entries"] if r["source"] in holdout and r["frames"]>=n]
    rng=random.Random(a.seed);sources=sorted({r["source"] for r in eligible})
    if len(sources)<a.clips:raise ValueError(f"Only {len(sources)} common held-out sources; reduce --clips")
    chosen=[]
    for source in rng.sample(sources,a.clips):
        row=rng.choice([r for r in eligible if r["source"]==source])
        x=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        start=rng.randrange(x.shape[-1]-n+1)
        chosen.append((row,start))
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    report={"kind":"paired-codec-benchmark-v1","seed":a.seed,"seconds":a.seconds,
            "clip_count":a.clips,"common_heldout_sources":len(sources),"clips":[],"models":{}}
    # No audio or source names in telemetry. Local indices and checkpoint
    # hash pin provenance for repeated comparisons.
    margin=2*48000;length=round(a.seconds*48000)
    for path,digest,step in infos:
        ae=asmr.load_codec(path,a.device).requires_grad_(False)
        if asmr.file_hash(path)!=digest:raise ValueError("Checkpoint changed during load; stop training")
        rows=[]
        for i,(row,start) in enumerate(chosen):
            x=np.array(np.load(Path(a.cache)/row["file"],mmap_mode="r")[:,start:start+n],dtype=np.float32)
            z=asmr.encode_blocks(ae,x,3)
            y=asmr.decode_blocks(ae,z,3)
            ref=x.T[margin:margin+length];rec=y[margin:margin+length]
            diag=diagnose_pair(ref,rec,48000,ae.hop)["summary"]
            metrics=dict({k:v for k,v in audio_metrics(ref,rec,48000).items() if isinstance(v,(int,float))},
                         fine_structure_correlation=diag["fine_structure_correlation"],
                         excess_grid_modulation_db=diag["excess_grid_modulation_db"])
            # Probe errors in *standardized* coordinates, so encoder scale
            # inflation cannot make the perturbation trivially smaller.
            rng_noise=np.random.default_rng(a.seed+i)
            std=z.std(axis=1,keepdims=True)
            noisy=z+.1*std*rng_noise.standard_normal(z.shape,dtype=np.float32)
            yy=asmr.decode_blocks(ae,noisy,3)[margin:margin+length]
            metrics["relative_noise_snr_db"]=ratio(np.mean(ref**2),np.mean((ref-yy)**2))
            metrics["relative_noise_penalty_db"]=ratio(np.mean((ref-yy)**2),np.mean((ref-rec)**2))
            entry={"metrics":metrics,"bands":band_metrics(ref,rec),"transients":transients(ref,rec)}
            rows.append(entry)
            print(f"{Path(path).stem} {step} clip {i+1}/{a.clips}: SNR={metrics['snr_db']:.2f}dB",flush=True)
        key=Path(path).stem
        if key in report["models"]:raise ValueError("Distinct checkpoint basenames required")
        report["models"][key]={"step":step,"checkpoint_sha256":digest,"latent_coordinates_per_second":ae.dim*ae.sr/ae.hop,
                               "median":summarize(rows),"clips":rows}
        del ae
        if a.device.startswith("cuda"):torch.cuda.empty_cache()
    # The clips key enables existing numeric-only evaluation export. Keep
    # per-model summaries and clip results, never PCM or latent arrays.
    asmr.atomic_json(out/"report.json",report)
    for key,value in report["models"].items():
        print(key,value["step"],value["median"]["metrics"],flush=True)

if __name__=="__main__":main()
