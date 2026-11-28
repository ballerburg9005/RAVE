#!/usr/bin/env python3
"""Opt-in, numeric-only training reports on a separate Git branch."""
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

BRANCH = "refs/heads/training-report"
MAX_RUNS = 24
MAX_POINTS = 300
SCALARS = {
    "step","recon","kl","val","loss","elapsed_seconds","steps_per_second",
    "peak_vram_gib","spatial_val","discriminator","adversarial","feature_matching",
}
PREFIXES = ("train/","validation/","performance/","spatial/","diverse_validation/",
            "flow_validation/","generated_latents/","reference_latents/","refinement/")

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
    return {"schema":1,"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "code_commit":git("rev-parse","HEAD"),"runs":result}

def publish(remote="origin"):
    root=Path(git("rev-parse","--show-toplevel"))
    if remote!="origin":
        raise ValueError("Training reports are enabled for origin only")
    report=snapshot(root)
    if not report["runs"]:
        print("Training report: no metrics yet; skipping.",file=sys.stderr)
        return
    raw=(json.dumps(report,indent=2,allow_nan=False)+"\n").encode()
    if len(raw)>8*1024*1024: raise ValueError("Report exceeds 8 MiB; refusing upload")
    blob=git("hash-object","-w","--stdin",data=raw)
    tree=git("mktree",data=f"100644 blob {blob}\treport.json\n".encode())
    remote_ref=git("ls-remote","--heads",remote,BRANCH)
    parent=[]
    if remote_ref:
        sha=remote_ref.split()[0]
        git("fetch","--no-tags","--no-write-fetch-head",remote,BRANCH)
        if git("rev-parse",f"{sha}^{{tree}}")==tree:
            print("Training report unchanged");return
        parent=["-p",sha]
    commit=git("commit-tree",tree,*parent,"-m","Training metrics snapshot")
    subprocess.run(["git","push","--no-verify",remote,f"{commit}:{BRANCH}"],check=True)
    print(f"Training report published: {len(report['runs'])} runs ({len(raw)//1024} KiB)",flush=True)

def install():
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
    print("Installed pre-push hook. Normal git push now publishes numeric metrics to training-report.")
    print("WARNING: if origin is public, these numeric metrics and run names are public too.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--install",action="store_true")
    group.add_argument("--publish",action="store_true")
    group.add_argument("--export",type=Path)
    a=p.parse_args()
    if a.install: install()
    elif a.publish: publish()
    else:
        report=snapshot(Path(git("rev-parse","--show-toplevel")))
        a.export.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
