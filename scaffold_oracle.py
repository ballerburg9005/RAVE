"""Held-out oracle scaffold comparison, without modifying any checkpoint."""
import argparse
import math
import random
from pathlib import Path
import numpy as np
import torch
import asmr
from autoregressive_prior import frozen,render_detail,ContiguousWindows
from evaluation import audio_metrics
from codec_audit import transient_fingerprint
from scipy.signal import welch


def acoustic_profile(x,sr):
    """Descriptive statistics, not a target for left/right symmetry.
    Measure spatial occupancy separately from abrupt spatial changes.
    """
    x=np.asarray(x,dtype=np.float64)
    f,p=welch(x,fs=sr,nperseg=min(8192,len(x)),axis=0)
    p=p.sum(axis=1);total=max(float(p.sum()),1e-30)
    bands={}
    edges=sorted(set(min(sr/2,v) for v in (0,100,300,1000,3000,sr/2)))
    for lo,hi in zip(edges[:-1],edges[1:]):
        mask=(f>=lo)&((f<=hi) if hi==sr/2 else (f<hi))
        bands[f"{lo:g}-{hi:g}Hz"]=float(p[mask].sum()/total)
    k=round(.25*sr);n=len(x)//k
    powers=(x[:n*k].reshape(n,k,2)**2).mean(1)
    ild=10*np.log10((powers[:,0]+1e-12)/(powers[:,1]+1e-12))
    active=powers.mean(1)>max(float(powers.mean(1).max())*1e-4,1e-12)
    adjacent=active[1:]&active[:-1]
    jump=np.abs(np.diff(ild))[adjacent]
    return dict(band_power_fraction=bands,
        overall_ild_db=float(10*np.log10(((x[:,0]**2).mean()+1e-12)/((x[:,1]**2).mean()+1e-12))),
        active_ild_quantiles_db=np.quantile(ild[active],[.1,.5,.9]).tolist() if active.any() else [],
        left_dominant_fraction=float((ild[active]>6).mean()) if active.any() else None,
        right_dominant_fraction=float((ild[active]<-6).mean()) if active.any() else None,
        adjacent_250ms_ild_jump_p90_db=float(np.quantile(jump,.9)) if len(jump) else None,
        active_window_count=int(active.sum()))


@torch.inference_mode()
def run(a):
    from training_report import auto_publish
    m,fingerprint=asmr.read_cache(a.cache)
    h,ck,digest=frozen(a.hierarchy,a.device)
    if ck["cache"]!=fingerprint or ck["codec_hash"]!=asmr.file_hash(a.codec):
        raise ValueError("Wrong frozen hierarchy, codec or cache")
    ae=asmr.load_codec(a.codec,a.device)
    if (asmr.SR,asmr.HOP,asmr.DIM)!=(m["sample_rate"],m["hop"],m["dim"]):
        raise ValueError("Codec geometry mismatch")
    window=ck["frames"]//h.block
    overlap=max(1,min(window-1,round(20*asmr.SR/asmr.HOP/h.block)))
    requested=max(1,math.ceil(a.seconds*asmr.SR/asmr.HOP/h.block))
    blocks=window+math.ceil(max(0,requested-window)/(window-overlap))*(window-overlap)
    n=blocks*h.block
    rows=[r for r in m["entries"] if r["source"] in set(m["holdout"])]
    sampler=ContiguousWindows(a.cache,rows,n,a.seed,asmr.HOP)
    if len(sampler.segments)<1:raise ValueError("No eligible held-out windows")
    pcm,pfinger=asmr.manifest(a.pcm,"pcm-v1")
    if pfinger!=m["source_cache"]:raise ValueError("Use the exact original PCM cache")
    originals={r["file"]:r for r in pcm["entries"]}
    mean=ck["mean"].to(a.device);std=ck["std"].to(a.device)
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise ValueError("Use a new comparison directory")
    out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed)
    sources=sorted({s[0] for s in sampler.segments});rng.shuffle(sources)
    report=[]
    for i,source in enumerate(sources[:a.clips]):
        s=rng.choice([s for s in sampler.segments if s[0]==source])
        start=rng.randrange(s[2]-n+1)
        raw=sampler.window(s,start).to(a.device)
        x=(raw-mean)/std
        c,r=h.split(x[None])
        # Source samples aligned to cached latent frames, including matching
        # sub-hop truncation at the ends of each PCM chunk.
        chunks=[];skip=start;remain=n
        for row in s[1]:
            if skip>=row["frames"]:skip-=row["frames"];continue
            take=min(remain,row["frames"]-skip)
            orig=originals[row["file"]]
            if orig["source"]!=row["source"]:raise ValueError("PCM source mismatch")
            pcm_array=np.load(Path(a.pcm)/row["file"],mmap_mode="r")
            chunks.append(np.array(pcm_array[:,skip*asmr.HOP:(skip+take)*asmr.HOP].T,dtype=np.float32))
            remain-=take;skip=0
            if not remain:break
        if remain:raise RuntimeError("Truncated PCM window")
        reference=np.concatenate(chunks)
        def dec(z):
            return asmr.decode_blocks(ae,(z*std+mean).T.cpu().numpy())
        codec=dec(x)
        guide=dec(h.guide(c)[0])
        oracle=dec(render_detail(h,c[0],window,overlap,a.steps,a.seed+i))
        # Same residual starting noise as oracle. Only scaffold is changed.
        shuffled=dec(render_detail(h,c[0].flip(0),window,overlap,a.steps,a.seed+i))
        # Normal hierarchical generation, independent of real recording.
        generated=dec(h.session(window*h.block,n,overlap*h.block,a.steps,a.seed+i,a.device))
        length=min(len(reference),round(a.seconds*asmr.SR))
        variants={"source":reference,"codec":codec,"guide-only":guide,
                  "oracle-detail":oracle,"reversed-guide":shuffled,"generated":generated}
        folder=out/f"clip-{i+1:02d}";folder.mkdir()
        metrics={};profiles={}
        for name,y in variants.items():
            y=y[:length]
            asmr.write_audio(folder/(name+".wav"),y)
            profiles[name]=acoustic_profile(y,asmr.SR)
            # Only aligned variants are assessed as reconstructions.
            if name in ("codec","guide-only","oracle-detail"):
                metrics[name]=dict(metrics=audio_metrics(reference[:length],y,asmr.SR),
                    transient=transient_fingerprint(reference[:length],y,asmr.SR))
        report.append(dict(clip=i+1,seconds=length/asmr.SR,metrics=metrics,profiles=profiles))
        asmr.atomic_json(out/"report.json",dict(kind="scaffold-oracle-v1",hierarchy_hash=digest,
                         hierarchy_step=ck["step"],sample_rate=asmr.SR,steps=a.steps,clips=report))
        print(f"Comparison {i+1}/{min(a.clips,len(sources))}: {folder}",flush=True)
    auto_publish(force=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("output");p.add_argument("--pcm",required=True)
    p.add_argument("--hierarchy",required=True);p.add_argument("--codec",required=True)
    p.add_argument("--seconds",type=asmr.positive,default=60);p.add_argument("--clips",type=asmr.integer,default=3)
    p.add_argument("--steps",type=asmr.integer,default=64);p.add_argument("--seed",type=int,default=42)
    p.add_argument("--device",default="cuda")
    run(p.parse_args())


if __name__=="__main__":main()
