#!/usr/bin/env python3
"""Resumable native 48 kHz codec run; choose tested losses and keep quality snapshots."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

def run(*args):
    print("+",sys.executable,*map(str,args),flush=True)
    subprocess.run([sys.executable,*map(str,args)],check=True)

def read(path):
    return json.loads(Path(path).read_text())

def measures(path):
    ck=Path(path);folder=ck.parent/(ck.stem+"-samples")
    panel=read(folder/"preview-latest.json")
    cohort=read(folder/"cohort-latest.json")
    clips=panel["clips"]
    if not clips or panel["step"]!=cohort["step"]:raise ValueError("Incomplete validation panel")
    def avg(key):return sum(float(c[key]) for c in clips)/len(clips)
    def diag(key):return sum(float(c["diagnostics"]["summary"][key]) for c in clips)/len(clips)
    m=dict(step=panel["step"],objective=float(cohort["mean"]["objective"]),
           snr=avg("snr_db"),spectral=avg("spectral_log_error_db"),
           ild=avg("local_ild_error_db"),rms=avg("local_rms_error_db"),
           grid=diag("excess_grid_modulation_db"),fine=diag("fine_structure_correlation"),
           envelope=diag("envelope_correlation"))
    if not all(math.isfinite(v) for v in m.values()):raise ValueError("Nonfinite validation")
    # Heuristic, held-out-only ranking. Never judge by grid alone (silence
    # would score well on grid). Preserve original loss and signed accuracy.
    m["score"]=m["objective"]+.15*m["spectral"]+.15*m["ild"]+.20*m["rms"]+.15*max(0,m["grid"])+.20*max(0,-m["snr"])-.5*m["fine"]
    return m

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",default="pcm48")
    p.add_argument("--hours",type=float,default=10.)
    p.add_argument("--output",default="runs/money48")
    a=p.parse_args()
    if not math.isfinite(a.hours) or a.hours<=0:raise ValueError("Hours must be positive")
    import torch
    import asmr
    if not torch.cuda.is_available():raise RuntimeError("CUDA required; refusing accidental CPU run")
    if not Path(a.cache).exists():
        run("asmr.py","ingest",Path.home()/"ASMR",a.cache,"--rate","48000")
    m,_=asmr.manifest(a.cache,"pcm-v1")
    if m["sample_rate"]!=48000:raise ValueError("Expected native 48 kHz PCM cache")
    eligible=[r for r in m["entries"] if r["frames"]>=math.ceil(6*48000/1024)*1024]
    if len({r["source"] for r in eligible})<8:raise ValueError("Full corpus requires at least eight independent recordings; use full pcm48, not pcm48-test")
    for row in m["entries"]:
        if not (Path(a.cache)/row["file"]).is_file():raise ValueError("Missing PCM chunk")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    state_path=out/"report.json"
    ck=out.parent/(out.name+".pt")
    best=out.parent/(out.name+"-selected.pt")
    if ck.exists() and not state_path.exists():raise ValueError("Checkpoint exists without overnight state; choose a different --output")
    subprocess.run(["git","config","--local","asmr.autoReport","true"],check=True)
    started=time.monotonic()
    try:
        if state_path.exists():
            state=read(state_path)
            if state["cache_hash"]!=asmr.manifest(a.cache,"pcm-v1")[1]:raise ValueError("Full PCM cache changed")
        else:
            # Three matched short probes on the existing small cache, if
            # present. Never let a missing optional probe block full training.
            phase,grid=2.,0.
            probe_results={}
            for name in ("micro-phase","micro-control","micro-grid"):
                path=Path("runs")/(name+".pt")
                try:probe_results[name]=measures(path)
                except (OSError,ValueError,KeyError):pass
            parent=Path("runs/micro-generalization.pt")
            gp=Path("runs/micro-grid.pt")
            if "micro-grid" not in probe_results and parent.exists() and not gp.exists() and Path("pcm48-test/manifest.json").is_file() and a.hours>=1:
                try:
                    run("asmr.py","train-codec","pcm48-test",gp,"--init-from",parent,"--architecture","hq","--structure-only","--seconds","6","--batch","2","--phase-weight","2","--grid-weight","4","--steps","1000","--every","1000")
                    probe_results["micro-grid"]=measures(gp)
                except (subprocess.CalledProcessError,OSError,ValueError,KeyError) as e:
                    print("Optional grid comparison failed; using phase-only baseline:",e,flush=True)
            v=probe_results.get("micro-grid");b=probe_results.get("micro-phase")
            if v and b and v["step"]==b["step"]==1000 and v["grid"]<=b["grid"]-.5 and v["snr"]>=b["snr"]-.3 and v["spectral"]<=b["spectral"]+.5 and v["ild"]<=b["ild"]+.5 and v["objective"]<=1.05*b["objective"]:
                grid=4.
            state=dict(cache_hash=asmr.manifest(a.cache,"pcm-v1")[1],phase_weight=phase,grid_weight=grid,
                       probes=probe_results,clips=[],best_score=None,best_step=None,regressions=0)
            asmr.atomic_json(state_path,state)
        print("Selected phase/grid weights:",state["phase_weight"],state["grid_weight"],flush=True)
        while True:
            remaining=a.hours*60-(time.monotonic()-started)/60
            if remaining<1:break
            if shutil.disk_usage(out).free<3*2**30:raise RuntimeError("Less than 3 GiB free; preserving checkpoints")
            minutes=min(remaining,30 if not ck.exists() else 60)
            args=["asmr.py","train-codec",a.cache,str(ck),"--architecture","hq","--fidelity","--transient-dim","16","--transient-stride","64","--structure-only","--seconds","6","--batch","2","--phase-weight",str(state["phase_weight"]),"--grid-weight",str(state["grid_weight"]),"--minutes",str(minutes),"--every","5000","--validation-minutes","30"]
            if ck.exists():args.append("--resume")
            run(*args)
            v=measures(ck)
            state["clips"].append(v)
            previous=state["best_score"]
            if previous is None or v["score"]<previous:
                asmr.retain_checkpoint(ck,best)
                state["best_score"]=v["score"];state["best_step"]=v["step"];state["regressions"]=0
            elif v["score"]>previous*1.35:
                state["regressions"]+=1
            else:state["regressions"]=0
            asmr.atomic_json(state_path,state)
            print("Overnight validation:",v,"selected step",state["best_step"],flush=True)
            recent=state["clips"][-3:]
            stalled=(len(recent)==3 and all(q["grid"]>8 and q["snr"]<0 and q["fine"]<.35 for q in recent) and recent[-1]["step"]-recent[0]["step"]>=10000 and recent[-1]["score"]>=.95*recent[0]["score"])
            if stalled:
                print("Stopping: persistent severe grid artifacts and weak waveform accuracy without meaningful progress. Selected checkpoint retained.",flush=True)
                break
            if state["regressions"]>=2:
                print("Stopping after two major held-out regressions; selected checkpoint retained.",flush=True)
                break
    finally:
        try:run("training_report.py","--publish","--metrics-only")
        except subprocess.CalledProcessError:print("Report upload failed; local metrics and checkpoints retained.",flush=True)
    print("Latest:",ck,"Selected:",best,flush=True)

if __name__=="__main__":
    main()
