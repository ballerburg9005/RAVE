"""Inference-only separation of HQ decoder branches on held-out recordings."""
import argparse
from pathlib import Path
import numpy as np
import torch
import asmr
from acoustic_diagnostics import grid_energy
from evaluation import audio_metrics
from training_report import auto_publish

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("output")
    p.add_argument("--codec",required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    m,fp=asmr.manifest(a.cache,"pcm-v1")
    if ck["cache"]!=fp:raise ValueError("Use original PCM cache")
    ae=asmr.load_codec(a.codec,a.device)
    if not getattr(ae,"transient_dim",0):raise ValueError("Requires dual-rate HQ codec")
    if not ck.get("structure_only"):raise ValueError("Probe assumes deterministic codec")
    hop=ae.hop;sr=ae.sr;margin=ae.valid_margin
    n=asmr.frames(8.)*hop
    _,va=asmr.split_entries(m["entries"],n,ck["seed"],set(ck["holdout"]))
    clips=asmr.choose_clips(a.cache,va,n,3,ck["seed"]+17)
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise ValueError("Choose fresh output directory")
    out.mkdir(parents=True,exist_ok=True)
    report=[]
    for i,(pcm,meta) in enumerate(clips):
        x=torch.as_tensor(np.array(pcm,copy=True),device=a.device)[None]
        z=ae.encode(x)
        slow=z[:,:ae.base_dim]
        low=ae.pqmf.inverse(ae.decoder(slow,noise=False))
        fast=ae.decoder.transient(slow,z[:,ae.base_dim:])
        center=slice(margin,-margin)
        def audio(v):return v[0,:,center].float().cpu().numpy().T
        ref=audio(x);lo=audio(low);hi=audio(fast);full=audio(low+fast)
        tag=f"clip-{i+1:02d}"
        variants={"reference":ref,"slow":lo,"fast":hi,"full":full,"target-residual":ref-lo,"error":full-ref}
        stats={}
        periods=sorted(set([16,ae.transient_stride,hop]+[16*int(np.prod(ae.ratios[:k])) for k in range(1,len(ae.ratios)+1)]))
        for name,y in variants.items():
            asmr.write_audio(out/(tag+"."+name+".wav"),y)
            grid={str(k):grid_energy(y,k) for k in periods}
            stats[name]=dict(rms=float(np.sqrt(np.mean(y.astype(np.float64)**2))),grid=grid,
                             excess_grid_db={str(k):float(10*np.log10((grid[str(k)]+1e-8)/(grid_energy(ref,k)+1e-8))) for k in periods})
        stats["full"]["metrics"]=audio_metrics(ref,full,sr)
        stats["slow"]["metrics"]=audio_metrics(ref,lo,sr)
        stats["fast"]["residual_metrics"]=audio_metrics(ref-lo,hi,sr)
        report.append(dict(clip=i+1,variants=stats))
    asmr.atomic_json(out/"report.json",dict(kind="codec-branch-probe-v1",step=ck["step"],hop=hop,sample_rate=sr,clips=report))
    auto_publish(force=True)

if __name__=="__main__":main()
