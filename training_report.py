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
import struct
import time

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
    "coarse_val","detail_val","shuffled_guide_val","guide_gain","future_val",
}
PREFIXES = ("train/","validation/","performance/","spatial/","diverse_validation/",
            "flow_validation/","history_validation/","generated_events/","reference_events/","generated_latents/","reference_latents/","refinement/","rotating_validation/","audit/","fixed_panel_validation/")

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
    """Read this project's scalar-only events without loading megabytes of WAV.
    Monitor writes scalar summaries as individual, small TFRecord events.
    Large events are preview audio or other non-scalar payloads. This fast
    path is specific to our writer, not a general TensorBoard event parser.
    """
    if not path.is_dir():return {}
    try:
        from tensorboard.compat.proto.event_pb2 import Event, SessionLog
    except ImportError:return {}
    points={}
    try:
        for eventfile in sorted(path.glob("events.out.tfevents.*")):
            with eventfile.open("rb") as f:
                end=os.fstat(f.fileno()).st_size
                while f.tell()+12<=end:
                    header=f.read(12)
                    length=struct.unpack("<Q",header[:8])[0]
                    if length+4>end-f.tell():break  # active writer's partial record
                    if length>128*1024:
                        f.seek(length+4,1)
                        continue
                    raw=f.read(length);f.seek(4,1)
                    event=Event.FromString(raw)
                    if event.HasField("session_log") and event.session_log.status==SessionLog.START:
                        points={k:[p for p in v if p[0]<event.step] for k,v in points.items()}
                    for value in event.summary.value:
                        if value.HasField("simple_value") and value.tag.startswith(PREFIXES) and number(value.simple_value):
                            points.setdefault(value.tag,[]).append([event.step,value.simple_value])
        return {k:thin(v) for k,v in points.items()}
    except Exception as e:
        print("Training report: scalar event read incomplete ("+type(e).__name__+"); exporting checkpoint metrics.",file=sys.stderr,flush=True)
        return {k:thin(v) for k,v in points.items()}


def read_json(path):
    try: return json.loads(path.read_text())
    except (OSError,ValueError): return {}

def numeric_tree(v):
    if number(v) or isinstance(v,bool): return v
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
    cache_path=root/"runs"/".report-audio-cache.json"
    previous=read_json(cache_path)
    cached={}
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
                hop=read_json(folder/"preview-latest.json").get("hop") or {12000:512,24000:1024,48000:2048}[sr]
                key=json.dumps([str(ref),str(rec),ref.stat().st_size,ref.stat().st_mtime_ns,rec.stat().st_size,rec.stat().st_mtime_ns,hop,sr,max_frames,step,kind,tag],separators=(",",":"))
                detail=previous.get(key)
                if detail is None:
                    print(f"  Analyzing {folder.name} {tag} (step {step})",flush=True)
                    detail=dict(clip=tag,kind=kind,step=step,sample_rate=sr,seconds=len(x)/sr,run=folder.name,
                                uploaded_seconds=min(len(x),max_frames)/sr,metrics=audio_metrics(x,y,sr),diagnostics=diagnose_pair(x,y,sr,hop),event_evidence=event_evidence(x,y,sr))
                else:print(f"  Reusing analysis for {folder.name} {tag} (step {step})",flush=True)
                cached[key]=detail
                files.update(blobs);size+=cost;details.append(detail)
            except (OSError,ValueError,RuntimeError) as e:
                print(f"Skipping incomplete audio pair: {type(e).__name__}",file=sys.stderr)
        if details: break
    if cached:
        tmp=cache_path.with_name(cache_path.name+f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(cached,allow_nan=False))
            tmp.replace(cache_path)
        except (OSError,ValueError) as e:
            print(f"Cannot cache audio analysis: {e}",file=sys.stderr,flush=True)
            tmp.unlink(missing_ok=True)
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
        start=time.monotonic()
        print(f"Reading numeric metrics: {name}",flush=True)
        result[name]={"history":history(log),"tensorboard":tb_scalars(runs/"tensorboard"/name)}
        print(f"  {time.monotonic()-start:.1f}s",flush=True)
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
        if "clips" in q or q.get("kind")=="capacity-overfit-v1" or ("reports" in q and ("diagnostic" in q or "diagnostic_codec" in q)): evaluations[folder.parent.name]=numeric_tree(q)
    return {"schema":4,"validation_cohorts":cohorts,"codec_audits":audits,"corpus":corpus_summary(root),"evaluations":evaluations,"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "code_commit":git("rev-parse","HEAD"),"runs":result}

def encode_report(report, limit=8*1024*1024):
    """Compact numeric JSON; thin historical series only if the byte cap demands it.
    Keep the first and latest snapshot of every capacity test, including all
    per-clip acoustic and microtransient measurements in retained snapshots.
    Never alter local reports or delete current evaluations to fit the cap.
    """
    def encode(v):
        return (json.dumps(v,separators=(",",":"),allow_nan=False)+"\n").encode()
    raw=encode(report)
    if len(raw)<=limit:return raw
    # Copy just the mutable containers, not the possibly huge metric trees.
    compact=dict(report)
    compact["runs"]={name:dict(run,tensorboard=dict(run.get("tensorboard",{})))
                     for name,run in report.get("runs",{}).items()}
    compact["evaluations"]={name:dict(ev) for name,ev in report.get("evaluations",{}).items()}
    for points,snapshots in ((150,32),(75,16),(32,8),(12,4),(2,2)):
        for run in compact["runs"].values():
            if "history" in run:run["history"]=thin(run["history"],points)
            run["tensorboard"]={k:thin(v,points) for k,v in run["tensorboard"].items()}
        for ev in compact["evaluations"].values():
            for key in ("snapshots","reports"):
                if isinstance(ev.get(key),list):ev[key]=thin(ev[key],snapshots)
        compact["report_compaction"]={"max_history_points":points,"max_capacity_snapshots":snapshots}
        raw=encode(compact)
        if len(raw)<=limit:
            print(f"Report compacted: at most {points} history points and {snapshots} capacity snapshots per series; first/latest retained",flush=True)
            return raw
    raise ValueError("Report exceeds size cap even after thinning histories; latest evaluations retained locally")


def publish(remote="origin",metrics_only=False):
    root=Path(git("rev-parse","--show-toplevel"))
    if remote!="origin":
        raise ValueError("Training reports are enabled for origin only")
    report=snapshot(root)
    if not report["runs"] and not report["evaluations"]:
        print("Training report: no metrics yet; skipping.",file=sys.stderr)
        return
    audio_enabled=git("config","--bool","--get","asmr.publicAudio")=="true" if subprocess.run(["git","config","--get","asmr.publicAudio"],capture_output=True).returncode==0 else False
    if audio_enabled and not metrics_only:
        print("Preparing opted-in public audio diagnostics (use --metrics-only to skip)",flush=True)
        files,details=audio_snapshot(root)
        report["audio_analysis"]=details
        if files:
            files["analysis.json"]=(json.dumps(details,allow_nan=False,indent=2)+"\n").encode()
            push_tree(remote,AUDIO_BRANCH,files,replace=True)
            print(f"Public audio: {len(details)} pairs; {sum(map(len,files.values()))//1024} KiB",flush=True)
    raw=encode_report(report)
    print(f"Uploading numeric report ({len(raw)//1024} KiB)",flush=True)
    files={"report.json":raw}
    # Small standalone current evaluations avoid the GitHub large-file read limit.
    for name,ev in report["evaluations"].items():
        if not re.fullmatch(r"[a-zA-Z0-9._-]+",name):continue
        summary=dict(ev)
        for key in ("snapshots","reports"):
            if isinstance(summary.get(key),list) and len(summary[key])>2:
                summary[key]=[summary[key][0],summary[key][-1]]
        files[f"evaluation-{name}.json"]=(json.dumps(summary,separators=(",",":"),allow_nan=False)+"\n").encode()
    for name,run in report["runs"].items():
        if not re.fullmatch(r"[a-zA-Z0-9._-]+",name):continue
        summary=dict(history=run["history"],tensorboard={k:thin(v,30) for k,v in run["tensorboard"].items()},
                     validation_cohort=report["validation_cohorts"].get(name+"-samples"),
                     codec_audit=report["codec_audits"].get(name+"-samples"))
        files[f"run-{name}.json"]=(json.dumps(summary,separators=(",",":"),allow_nan=False)+"\n").encode()
    push_tree(remote,BRANCH,files)
    print(f"Training report published: {len(report['runs'])} runs ({len(raw)//1024} KiB)",flush=True)

# Opt-in automatic numeric reports from training processes. Never upload audio.
# Publishing is best effort and cannot invalidate a completed checkpoint.
_last_auto_report=time.monotonic()

def auto_publish(force=False):
    global _last_auto_report
    if not force and time.monotonic()-_last_auto_report<900:return
    try:
        setting=subprocess.run(["git","config","--local","--bool","--get","asmr.autoReport"],
                               capture_output=True,text=True,timeout=5)
        if setting.returncode or setting.stdout.strip()!="true":return
        _last_auto_report=time.monotonic()
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"--publish","--metrics-only"],
                       check=True,timeout=120)
    except (OSError,subprocess.SubprocessError) as e:
        print(f"Automatic numeric report failed ({type(e).__name__}); local results are safe. Retry python training_report.py --publish --metrics-only",file=sys.stderr,flush=True)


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
    p.add_argument("--metrics-only",action="store_true",help="Skip public audio analysis/upload for this publish; does not change opt-in settings")
    a=p.parse_args()
    if a.metrics_only and not a.publish:p.error("--metrics-only requires --publish")
    if a.public_audio and not a.install: p.error("--public-audio requires --install")
    if a.install: install(a.public_audio)
    elif a.publish: publish(metrics_only=a.metrics_only)
    else:
        report=snapshot(Path(git("rev-parse","--show-toplevel")))
        a.export.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
