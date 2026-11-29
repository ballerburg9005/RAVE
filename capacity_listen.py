"""Long matched listening previews from saved deterministic capacity/refinement states.

No training or checkpoint writes. Extra context comes from the original PCM
chunk; output is centered on the original test event where possible.
"""
import argparse
import math
from pathlib import Path

import numpy as np
import torch
import asmr
from hq_codec import RATIOS
from evaluation import audio_metrics
from codec_audit import microtransient_metrics


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("output")
    p.add_argument("--codec",required=True);p.add_argument("--refinement",required=True)
    p.add_argument("--seconds",type=float,default=6.)
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if a.seconds<=0:p.error("Seconds must be positive")
    out=Path(a.output)
    if out.exists() and any(out.iterdir()):raise ValueError("Choose new output directory")
    parent=asmr.file_hash(a.codec)
    base=torch.load(a.codec,map_location="cpu",weights_only=True)
    refined=torch.load(a.refinement,map_location="cpu",weights_only=True)
    m,fp=asmr.manifest(a.cache,"pcm-v1")
    if base["settings"]["cache"]!=fp or refined["settings"]["cache"]!=fp or refined["settings"]["parent"]!=parent:
        raise ValueError("Source checkpoint/refinement/cache mismatch")
    ae=asmr.build_codec(base["settings"]["config"]).to(a.device).eval().requires_grad_(False)
    ae.load_state_dict(base["model"]);asmr.geometry(ae.sr,ae.hop,ae.dim)
    baseline_decoder={k:v.detach().cpu().clone() for k,v in ae.decoder.state_dict().items()}
    hop=ae.hop;sr=ae.sr
    alignment=16*math.prod(RATIOS[sr])
    original_n=math.ceil(base["settings"]["seconds"]*sr/alignment)*alignment
    margin=math.ceil(ae.valid_margin/hop)
    wanted=max(1,round(a.seconds*sr/hop))
    rows={r["file"]:r for r in m["entries"]}
    report=[]
    out.mkdir(parents=True,exist_ok=True)
    for i,info in enumerate(base["reports"][0]["clips"]):
        row=rows[info["file"]]
        pcm=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        original_start=info["offset_samples"]-row["offset_samples"]
        # Retain original codec hop alignment while extending listening window.
        phase=original_start%hop
        available=(pcm.shape[-1]-phase)//hop
        length=min(wanted,available-2*margin)
        if length<1:raise ValueError("PCM chunk too short for valid context")
        anchor=(original_start-phase+original_n/2)/hop
        start=max(margin,min(available-margin-length,round(anchor-length/2)))
        lo=phase+(start-margin)*hop;hi=phase+(start+length+margin)*hop
        clip=np.array(pcm[:,lo:hi],dtype=np.float32)
        x=torch.from_numpy(clip[None]).to(a.device)
        z=ae.encode(x)
        center=slice(margin*hop,(margin+length)*hop)
        reference=clip[:,center].T
        tag=f"clip-{i+1:02d}"
        asmr.write_audio(out/(tag+".reference.wav"),reference)
        metrics={}
        variants=[]
        for name,weights in [("baseline",baseline_decoder),("refined",refined["decoder"])]:
            ae.decoder.load_state_dict(weights)
            y=ae.decode(z,noise=False)[0,:,center].cpu().numpy().T
            asmr.write_audio(out/(tag+"."+name+".wav"),y)
            metrics[name]=dict(metrics=audio_metrics(reference,y,sr),microtransient=microtransient_metrics(reference,y,sr))
            variants.append(y)
        gap=np.zeros((round(sr*.35),2),np.float32)
        # Same gain throughout; reference, baseline, refined separated by silence.
        asmr.write_audio(out/(tag+".compare.wav"),np.concatenate([reference,gap,variants[0],gap,variants[1]]))
        report.append(dict(clip=i+1,seconds=len(reference)/sr,original_event_center_seconds=(anchor-start)*hop/sr,**metrics))
    asmr.atomic_json(out/"report.json",dict(kind="capacity-listening-v1",parent_step=base["step"],refinement_step=refined["step"],clips=report))
    print("Compare WAV order: original / baseline / refined. Extended regions were not necessarily in capacity supervision.",flush=True)


if __name__=="__main__":
    main()
