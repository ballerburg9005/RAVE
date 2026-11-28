#!/usr/bin/env python3
"""Opt-in, numeric-only training reports on a separate Git branch."""
import argparse
import datetime
import json
import math
import re
import io
import os
from pathlib import Path
import subprocess
import sys

BRANCH = "refs/heads/training-report"
MAX_RUNS = 24
MAX_POINTS = 300
AUDIO_BRANCH = "refs/heads/training-audio"
MAX_AUDIO_BYTES = 16*1024*1024
PREVIEW_SECONDS = (3,6,12)
MAX_PAIRS = 3
SCALARS = {
    "step","recon","kl","val","loss","elapsed_seconds","steps_per_second",
    "peak_vram_gib","spatial_val","discriminator","adversarial","feature_matching","lr",
}
PREFIXES = ("train/","validation/","performance/","spatial/","diverse_validation/",
            "flow_validation/","generated_latents/","reference_latents/","refinement/","rotating_validation/","audit/","fixed_panel_validation/")

def git(*args, data=None):
    return subprocess.check_output(["git",*args],input=data).decode().strip()

def number(v):
    return type(v) in (int,float) and math.isfinite(v)

def thin(items,limit=MAX_POINTS):
    if len(items)<=limit: return items
    return [items[round(i*(len(items)-1)/(limit-1))] for i in range(limit)]

def history(path):
    points=[]
    with path.open() as f:
        for line in f:
            try:
                row=json.loads(line)
                if not isinstance(row,dict) or not number(row.get("step")): continue
                points.append({k:v for k,v in row.items() if k in SCALARS and number(v)})
            except (ValueError,TypeError): pass
    return thin(points)

def tb_scalars(path):
    if not path.is_dir(): return {}
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError: return {}
    try:
        acc=EventAccumulator(str(path),size_guidance={"scalars":MAX_POINTS,"audio":1,"images":1,"histograms":1,"tensors":1}).Reload()
        return {tag:thin([[e.step,e.value] for e in acc.Scalars(tag) if number(e.value)])
                for tag in acc.Tags().get("scalars",[]) if tag.startswith(PREFIXES)}
    except Exception as e:
        print("Training report: TensorBoard read incomplete ("+type(e).__name__+"); exporting checkpoint metrics.",file=sys.stderr)
        return {}


def read_json(path):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}

def numeric_tree(v):
    if number(v): return v
    if isinstance(v,list): return [numeric_tree(x) for x in v]
    if isinstance(v,dict): return {k:numeric_tree(x) for k,x in v.items() if k not in ("source","file","reference","reconstruction","offset_samples","start_seconds")}
    return None

def pair_paths(folder):
    p=read_json(folder/"preview-latest.json")
    if p.get("clips"):
        out=[]
        for c in p["clips"]:
            ref=(folder/c["reference"]).resolve();rec=(folder/c["reconstruction"]).resolve()
            if ref.is_relative_to(folder.resolve()) and rec.is_relative_to(folder.resolve()) and ref.is_file() and rec.is_file():
                out.append((ref,rec,c.get("kind"),p.get("step")))
        # New panels already have order 3s anchor, 6s fresh, 12s fresh.
        if len(out)<=MAX_PAIRS: return out
        fresh=[v for v in out if v[2]=="rotating"];fixed=[v for v in out if v[2]=="anchors"]
        return (fixed[:1]+fresh[:2]+fixed[1:]+fresh[2:])[:MAX_PAIRS]
    # Running jobs on previous versions: use newest complete shared step.
    groups=sorted((folder/"diverse").glob("clip-*"))
    steps=[{int(x.stem[5:]) for x in g.glob("step-*.wav") if x.stem[5:].isdigit()} for g in groups if (g/"reference.wav").is_file()]
    if steps and set.intersection(*steps):
        step=max(set.intersection(*steps))
        return [(g/"reference.wav",g/f"step-{step}.wav","legacy",step) for g in groups if (g/"reference.wav").is_file() and (g/f"step-{step}.wav").is_file()][:MAX_PAIRS]
    return []

def audio_snapshot(root):
    import numpy as np
    import soundfile as sf
    from acoustic_diagnostics import diagnose_pair, event_evidence
    from evaluation import audio_metrics
    files={};details=[];size=0
    folders=sorted((root/"runs").glob("*-samples"),key=lambda p:p.stat().st_mtime,reverse=True)
    for folder in folders:
        pairs=pair_paths(folder)
        if not pairs: continue
        for i,(ref,rec,kind,step) in enumerate(pairs):
            try:
                x,sr=sf.read(ref,frames=20*48000,always_2d=True,dtype="float32")
                y,rate=sf.read(rec,frames=20*48000,always_2d=True,dtype="float32")
                if sr!=rate or x.shape!=y.shape or x.shape[1]!=2 or sr not in (12000,24000,48000): continue
                seconds=PREVIEW_SECONDS[i]
                x=x[:seconds*sr];y=y[:seconds*sr]
                if not len(x) or not np.isfinite(x).all() or not np.isfinite(y).all(): continue
                tag=f"clip-{i+1:02d}"
                blobs={}
                # 3+6+12 seconds of paired native 48kHz float stereo WAV
                # is under 16 MiB, including headers.
                max_frames=seconds*sr
                for label,z in (("reference",x),("reconstruction",y)):
                    buf=io.BytesIO();sf.write(buf,z[:max_frames],sr,format="WAV",subtype="FLOAT")
                    blobs[f"{tag}.{label}.wav"]=buf.getvalue()
                cost=sum(map(len,blobs.values()))
                if size+cost>MAX_AUDIO_BYTES: break
                hop={12000:512,24000:1024,48000:2048}[sr]
                detail=dict(clip=tag,kind=kind,step=step,sample_rate=sr,seconds=len(x)/sr,run=folder.name,
                            uploaded_seconds=min(len(x),max_frames)/sr,metrics=audio_metrics(x,y,sr),diagnostics=diagnose_pair(x,y,sr,hop),event_evidence=event_evidence(x,y,sr))
                files.update(blobs);size+=cost;details.append(detail)
            except (OSError,ValueError,RuntimeError) as e:
                print(f"Skipping incomplete audio pair: {type(e).__name__}",file=sys.stderr)
        if details: break
    return files,details

def push_tree(remote,branch,files,replace=False):
    entries=[]
    for name,data in sorted(files.items()):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+",name): raise ValueError("Invalid export filename")
        blob=git("hash-object","-w","--stdin",data=data)
        entries.append(f"100644 blob {blob}\t{name}\n")
    tree=git("mktree",data="".join(entries).encode())
    ref=git("ls-remote","--heads",remote,branch)
    old=ref.split()[0] if ref else ""
    parent=[]
    if old:
        git("fetch","--no-tags","--no-write-fetch-head",remote,branch)
        if git("rev-parse",f"{old}^{{tree}}")==tree: return
        if not replace: parent=["-p",old]
    commit=git("commit-tree",tree,*parent,"-m","Training report snapshot")
    args=["git","push","--no-verify"]
    if replace: args.append(f"--force-with-lease={branch}:{old}")
    subprocess.run([*args,remote,f"{commit}:{branch}"],check=True)

def corpus_summary(root):
    """Aggregate precomputed source profiles; never read/upload corpus waveforms."""
    import statistics
    from collections import Counter
    def describe(values):
        values=sorted(v for v in values if number(v))
        if not values: return {}
        return dict(min=values[0],p10=values[round(.1*(len(values)-1))],
                    median=statistics.median(values),p90=values[round(.9*(len(values)-1))],max=values[-1])
    result={}
    for folder in sorted(root.glob("pcm*"))[:8]:
        m=read_json(folder/"manifest.json")
        if m.get("kind")!="pcm-v1" or not number(m.get("sample_rate")) or m["sample_rate"]<=0: continue
        rows=m.get("entries",[]); profiles=[r.get("profile") or {} for r in rows]
        band_names=sorted({k for p in profiles for k in p.get("band_energy_relative_db",{})})
        result[folder.name]=dict(sample_rate=m["sample_rate"],recordings=len({r.get("source") for r in rows}),
            chunks=len(rows),audio_hours=sum(r.get("frames",0) for r in rows)/m["sample_rate"]/3600,
            source_codecs=dict(Counter(str(r.get("audio",{}).get("codec_name",r.get("audio",{}).get("codec","unknown"))) for r in rows)),
            metrics={k:describe([p.get(k) for p in profiles]) for k in
                ("rms_dbfs","peak","clip_fraction","stereo_correlation","level_difference_db","rolloff95_hz","rolloff99_hz")},
            bands={k:describe([p.get("band_energy_relative_db",{}).get(k) for p in profiles]) for k in band_names})
    return result

def snapshot(root):
    root=Path(root)
    runs=root/"runs"
    logs=sorted(runs.glob("*.metrics.jsonl"),key=lambda p:p.stat().st_mtime,reverse=True)[:MAX_RUNS]
    result={}
    for log in logs:
        name=log.name.removesuffix(".metrics.jsonl")
        # Do not include source titles, paths, config text, audio, checkpoints,
        # device serials, user names, or any arbitrary text from training logs.
        result[name]={"history":history(log),"tensorboard":tb_scalars(runs/"tensorboard"/name)}
    cohorts={}
    for folder in sorted(runs.glob("*-samples"),key=lambda p:p.stat().st_mtime,reverse=True)[:MAX_RUNS]:
        q=read_json(folder/"cohort-latest.json")
        if q:cohorts[folder.name]=numeric_tree(q)
    audits={}
    for folder in sorted(runs.glob("*-samples"),key=lambda p:p.stat().st_mtime,reverse=True)[:MAX_RUNS]:
        q=read_json(folder/"audit-latest.json")
        if q: audits[folder.name]=numeric_tree(q)
    evaluations={}
    for folder in sorted(runs.glob("*/report.json"),key=lambda p:p.stat().st_mtime,reverse=True)[:8]:
        q=read_json(folder)
        if "clips" in q: evaluations[folder.parent.name]=numeric_tree(q)
    return {"schema":4,"validation_cohorts":cohorts,"codec_audits":audits,"corpus":corpus_summary(root),"evaluations":evaluations,"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "code_commit":git("rev-parse","HEAD"),"runs":result}

def publish(remote="origin"):
    root=Path(git("rev-parse","--show-toplevel"))
    if remote!="origin":
        raise ValueError("Training reports are enabled for origin only")
    report=snapshot(root)
    if not report["runs"]:
        print("Training report: no metrics yet; skipping.",file=sys.stderr)
        return
    audio_enabled=git("config","--bool","--get","asmr.publicAudio")=="true" if subprocess.run(["git","config","--get","asmr.publicAudio"],capture_output=True).returncode==0 else False
    if audio_enabled:
        files,details=audio_snapshot(root)
        report["audio_analysis"]=details
        if files:
            files["analysis.json"]=(json.dumps(details,allow_nan=False,indent=2)+"\n").encode()
            push_tree(remote,AUDIO_BRANCH,files,replace=True)
            print(f"Public audio: {len(details)} pairs; {sum(map(len,files.values()))//1024} KiB",flush=True)
    raw=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if len(raw)>8*1024*1024: raise ValueError("Report exceeds 8 MiB; refusing upload")
    push_tree(remote,BRANCH,{"report.json":raw})
    print(f"Training report published: {len(report['runs'])} runs ({len(raw)//1024} KiB)",flush=True)

def install(public_audio=False):
    root=Path(git("rev-parse","--show-toplevel"))
    if subprocess.run(["git","config","--get","core.hooksPath"],capture_output=True).returncode==0:
        raise ValueError("Custom core.hooksPath detected; install manually, existing hooks are not modified")
    hook=Path(git("rev-parse","--git-path","hooks/pre-push"))
    if not hook.is_absolute(): hook=Path.cwd()/hook
    hook.parent.mkdir(parents=True,exist_ok=True)
    body='''#!/bin/sh
# ASMR training report hook (opt-in)
# Consume the outer push's ref list before making a separate report push.
cat >/dev/null
if [ "$1" != origin ]; then exit 0; fi
root=$(git rev-parse --show-toplevel) || exit 1
python3 "$root/training_report.py" --publish
'''
    if hook.exists() and hook.read_text()!=body:
        raise ValueError("Existing pre-push hook; refusing to overwrite. Add python3 training_report.py --publish manually.")
    hook.write_text(body);hook.chmod(0o755)
    if public_audio: git("config","asmr.publicAudio","true")
    print("Installed pre-push hook. Normal git push now publishes numeric metrics to training-report.")
    print("WARNING: if origin is public, these numeric metrics and run names are public too.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--install",action="store_true")
    group.add_argument("--publish",action="store_true")
    group.add_argument("--export",type=Path)
    p.add_argument("--public-audio",action="store_true",help="Explicitly allow public preview excerpts on training-audio branch")
    a=p.parse_args()
    if a.public_audio and not a.install: p.error("--public-audio requires --install")
    if a.install: install(a.public_audio)
    elif a.publish: publish()
    else:
        report=snapshot(Path(git("rev-parse","--show-toplevel")))
        a.export.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
