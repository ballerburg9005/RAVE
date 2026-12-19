"""Non-destructive quality diagnostics. None of these metrics measures tingles."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from .data import SR,EVENT,PHYS,event_features,sha


def pcm_features(path, seconds=None):
    with tempfile.TemporaryDirectory() as td:
        raw=Path(td)/"x.raw"
        cmd=["ffmpeg","-v","error","-i",str(path),"-map","0:a:0"]
        if seconds: cmd+=["-t",str(seconds)]
        subprocess.run(cmd+["-ar",str(SR),"-ac","2","-f","f32le",str(raw)],check=True)
        x=np.memmap(raw,dtype="<f4",mode="r").reshape(-1,2)
        if not len(x): raise ValueError("Empty audio")
        features=event_features(x)
        peak=float(max(np.max(np.abs(x[i:i+SR*5])) for i in range(0,len(x),SR*5)))
        del x
        return features,peak


def phase_metrics(reference, reconstructed, seconds=None, offset=0):
    """Energy-weighted circular interaural phase error in eight bands.
    This is a diagnostic on paired recordings, not a perceptual score.
    """
    edges=(0,150,500,1500,3500,7000,11000,16000,24001)
    size=2048;hop=1024
    bins=[(np.fft.rfftfreq(size,1/SR)>=a)&(np.fft.rfftfreq(size,1/SR)<b) for a,b in zip(edges,edges[1:])]
    sums=np.zeros(8);weight=np.zeros(8);missing=np.zeros(8)
    with tempfile.TemporaryDirectory() as td:
        arrays=[]
        for i,path in enumerate((reference,reconstructed)):
            raw=Path(td)/f"{i}.raw"
            cmd=["ffmpeg","-v","error"]
            if i==0 and offset: cmd+=["-ss",str(offset)]
            cmd+=["-i",str(path),"-map","0:a:0"]
            if seconds: cmd+=["-t",str(seconds)]
            subprocess.run(cmd+["-ar",str(SR),"-ac","2","-f","f32le",str(raw)],check=True)
            arrays.append(np.memmap(raw,dtype="<f4",mode="r").reshape(-1,2))
        n=min(map(len,arrays))
        win=np.hanning(size)
        for a in range(0,max(0,n-size+1),hop*128):
            starts=np.arange(a,min(a+hop*128,n-size+1),hop)
            if not len(starts): continue
            inds=starts[:,None]+np.arange(size)
            cross=[]
            for arr in arrays:
                sp=np.fft.rfft(arr[inds]*win[None,:,None],axis=1)
                cross.append(sp[:,:,0]*sp[:,:,1].conj())
            c0,c1=cross
            w=np.abs(c0);available=np.abs(c1)>1e-12
            angle=np.abs(np.angle(c0*c1.conj()))
            angle=np.where(available,angle,np.pi/2)
            for j,k in enumerate(bins):
                weight[j]+=w[:,k].sum()
                sums[j]+=(w[:,k]*angle[:,k]).sum()
                missing[j]+=(w[:,k]*(~available[:,k])).sum()
        del arrays
    return dict(band_edges_hz=edges,
                weighted_interaural_phase_error_degrees=[float(s/w*180/np.pi) if w>1e-12 else None for s,w in zip(sums,weight)],
                weighted_missing_phase_fraction=[float(m/w) if w>1e-12 else None for m,w in zip(missing,weight)])

def windows(plan, frames=15, stride=5):
    if len(plan)<frames: return np.empty((0,frames*plan.shape[1]),np.float32)
    return np.stack([plan[a:a+frames].reshape(-1) for a in range(0,len(plan)-frames+1,stride)])


def nearest(query, bank):
    if not len(query) or not len(bank): return None
    best=[]
    for a in range(0,len(query),128):
        dist=np.full(min(128,len(query)-a),np.inf)
        for b in range(0,len(bank),512):
            dist=np.minimum(dist,cdist(query[a:a+128],bank[b:b+512],"sqeuclidean").min(1))
        best.extend(np.sqrt(dist/query.shape[1]).tolist())
    return np.quantile(best,[0,.1,.5,.9]).tolist()


def audit(root,audio):
    root=Path(root);audio=Path(audio)
    meta=json.loads(audio.with_suffix(".meta.json").read_text())
    d=json.loads((root/"dataset.json").read_text())
    if sha(root/"dataset.json")!=meta["dataset"]: raise ValueError("Dataset mismatch")
    # Decode only generated output and held-out source when paired.
    q,peak=pcm_features(audio)
    report={"audio":str(audio),"peak_float":peak,"duration_seconds":meta["seconds"],"note":"Descriptors only; listen to original, reconstruction and generation on headphones."}
    if meta.get("texture_guide") is not None: report["texture_guide"]=meta["texture_guide"]
    sid=meta.get("reconstruct") or meta.get("oracle")
    if sid:
        source=next(r for r in d["records"] if r["id"]==sid and r["split"]=="val")
        if sha(source["path"])!=source["sha256"]: raise ValueError("Source changed")
        p,reference_peak=pcm_features(source["path"],meta["seconds"])
        n=min(len(p),len(q));p,q=p[:n],q[:n]
        delta=q-p
        # Natural log amplitudes => dB; spectral energies => 10 log10.
        report.update(reference_peak=reference_peak,
          median_ear_rms_abs_error_db=(np.median(np.abs(delta[:,:2]),0)*20/np.log(10)).tolist(),
          median_mid_side_abs_error_db=(np.median(np.abs(delta[:,2:4]),0)*20/np.log(10)).tolist(),
          median_interaural_correlation_abs_error=float(np.median(np.abs(delta[:,4]))),
          median_spectral_band_abs_error_db=(np.median(np.abs(delta[:,12:20]),0)*10/np.log(10)).tolist())
        if meta.get("reconstruct"):
            report["paired_binaural_phase"]=phase_metrics(source["path"],audio,meta["seconds"])
    else:
        bank=[];held=[]
        for r in d["records"]:
            p=np.load(root/f"{r['id']}.plan.npy")
            w=windows(p)
            if len(w):
                # Bound diagnostic size and CPU cost while spanning every recording.
                w=w[::max(1,len(w)//400)]
                (bank if r["split"]=="train" else held).append(w)
        if bank and held:
            bank=np.concatenate(bank);held=np.concatenate(held)
            p=np.load(audio.with_suffix(".plan.npy"))
            report["generated_plan_nearest_train_rms_quantiles"]=nearest(windows(p),bank)
            report["heldout_plan_nearest_train_rms_quantiles"]=nearest(held[::max(1,len(held)//256)],bank)
            report["novelty_warning"]="A small distance relative to held-out may indicate reuse; sparse behavioral matching cannot exclude waveform memorization."
    print(json.dumps(report,indent=2))


def main():
    p=argparse.ArgumentParser();p.add_argument("--cache",required=True);p.add_argument("audio")
    a=p.parse_args();audit(a.cache,a.audio)


if __name__=="__main__": main()
