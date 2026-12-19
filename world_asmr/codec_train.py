"""Budgeted training of the original RAVE 2.4 stereo v2 codec.

The calibration is the first real optimizer updates of the final model.
Resume that very checkpoint with a throughput-derived phase-1 boundary.
No alternative codec, no restarted experiment.
"""
import argparse
import fcntl
import json
import math
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from .data import json_write,sha


def phase_schedule(batches,seconds,budget,share=.4,manual=None):
    if batches<1 or seconds<=0 or budget<=seconds or not .2<=share<=.65:
        raise ValueError("Not enough valid calibration or time remaining")
    rate=batches/seconds  # Includes setup, validation and checkpoint overhead; conservative.
    total=rate*budget
    target=max(batches+1,round(total*share),20000)
    if manual is not None:
        if not batches<manual<=1000000: raise ValueError("Manual phase boundary must exceed calibration and be <=1M")
        target=manual
    elif total<30000 or target/rate>budget*.75:
        raise ValueError("Calibration suggests insufficient time for both stock RAVE phases. Check throughput; use an explicit --phase1-batches only if you understand the tradeoff.")
    target=min(target,1000000)
    return dict(calibration_batches=batches,calibration_seconds=seconds,
                estimated_phase1_batches_per_second=rate,estimated_phase1_hours=target/rate/3600,
                phase1_batches=target,phase1_share=share,manual_phase1=manual,
                note="Conservative short phase-1 throughput estimate; adversarial batches may be slower; not a convergence guarantee")


def latest_checkpoint(root):
    import torch
    paths=sorted(Path(root).rglob("*.ckpt"),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    for p in paths:
        try:
            ck=torch.load(p,map_location="cpu",weights_only=False)
            step=int(ck["global_step"])
            if step<0: continue
            warm=None
            for key,v in ck.get("callbacks",{}).items():
                if str(key).split("{")[0].endswith("WarmupCallback") and "Beta" not in str(key) and isinstance(v,dict) and "training_steps" in v:
                    warm=int(v["training_steps"]);break
            return p,step,warm if warm is not None else step
        except Exception as e:
            print("Skipping unreadable local checkpoint",p,e,flush=True)
    raise RuntimeError("No readable checkpoint in codec run")


def run_folder(root):
    paths=list(Path(root).glob("*/config.gin"))
    if len(paths)!=1: raise RuntimeError(f"Expected a single RAVE run/config under {root}, found {len(paths)}")
    return paths[0].parent


def child(cmd,state,statepath,budget,stage):
    left=budget-state["spent_seconds"]
    if left<=1: return "budget",None
    # Reserve bounded shutdown time within the same budget.
    grace=min(600.,max(.5,left*.1))
    start=time.monotonic()
    proc=subprocess.Popen(cmd,start_new_session=True)
    state.update(active_since=time.time(),active_pid=proc.pid)
    json_write(statepath,state)
    result="normal"
    try:
        proc.wait(timeout=max(.1,left-grace))
    except (subprocess.TimeoutExpired,KeyboardInterrupt) as e:
        result="budget" if isinstance(e,subprocess.TimeoutExpired) else "interrupted"
        try: os.killpg(proc.pid,signal.SIGINT)
        except ProcessLookupError: pass
        wait=max(.1,min(grace,budget-state["spent_seconds"]-(time.monotonic()-start)))
        try: proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
    finally:
        elapsed=time.monotonic()-start
        state["spent_seconds"]+=elapsed
        if stage=="calibrate": state["calibration_seconds"]+=elapsed
        if proc.poll() is not None:
            state.update(active_since=None,active_pid=None,last_exit=proc.returncode,last_result=result)
        else:
            # Keep a live-child marker if an unexpected interruption occurred.
            state["active_since"]=time.time()
        json_write(statepath,state)
    if result=="normal" and proc.returncode!=0:
        raise RuntimeError(f"RAVE returned {proc.returncode}; inspect real training logs before resuming")
    return result,proc.returncode


def run(args):
    if not 0<args.hours<=120 or not 10<=args.calibration_steps<=5000 or not .2<=args.phase1_share<=.65 or args.batch<1:
        raise ValueError("Invalid codec budget, calibration or batch")
    cli=shutil.which(args.rave_bin)
    if cli is None: raise RuntimeError("RAVE 2.4 executable not found; install archive/upstream-rave")
    # Exact archive version is tested locally; reject the older PyPI implementation.
    from rave.version import __version__
    if not __version__.startswith("2.4"):
        raise RuntimeError(f"This schedule wrapper requires RAVE 2.4.x, found {__version__}")
    base=Path(args.out).resolve();db=Path(args.db).resolve()
    if not db.exists(): raise FileNotFoundError(db)
    if base==db or db in base.parents: raise ValueError("Output must be outside the training database")
    base.mkdir(parents=True,exist_ok=True)
    statepath=base/"codec_budget.json";runs=base/"runs";runs.mkdir(exist_ok=True)
    budget=args.hours*3600
    settings=dict(db=str(db),hours=args.hours,batch=args.batch,device=args.device,workers=args.workers,
                  calibration_steps=args.calibration_steps,phase1_share=args.phase1_share,
                  phase1_batches=args.phase1_batches,name=args.name,rave_version=__version__)
    with open(base/"codec.lock","a") as lock:
        try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError("Another codec budget controller is running")
        if statepath.exists():
            state=json.loads(statepath.read_text())
            if state["settings"]!=settings:
                previous=dict(state["settings"]);current=dict(settings)
                previous.pop("phase1_batches",None);current.pop("phase1_batches",None)
                if state["stage"]!="calibrate" or previous!=current:
                    raise ValueError("Codec run options changed; keep the original settings for resume")
                # Permit a deliberate phase override after a completed calibration
                # that failed the throughput gate, retaining all previous updates.
                state["settings"]=settings
            if state.get("active_since") is not None:
                pid=state.get("active_pid")
                if pid:
                    try: os.kill(pid,0)
                    except ProcessLookupError: pass
                    else: raise RuntimeError("Previous training PID may still be running; inspect it, do not launch a duplicate")
                # Count time since the last recorded launch conservatively if the controller crashed.
                lost=max(0,time.time()-state["active_since"])
                state["spent_seconds"]+=lost
                if state["stage"]=="calibrate": state["calibration_seconds"]+=lost
                state.update(active_since=None,active_pid=None)
        else:
            if list(runs.iterdir()): raise ValueError("Run directory is not new and has no budget state")
            state=dict(settings=settings,stage="calibrate",spent_seconds=0.,calibration_seconds=0.,active_since=None,active_pid=None)
        json_write(statepath,state)
        common=[cli,"train","--config","v2","--stereo","--normalize","none","--augment","mute",
                "--override","SAMPLING_RATE=48000","--name",args.name,"--db_path",str(db),"--out_path",str(runs),
                "--device",args.device,"--batch",str(args.batch),"--workers",str(args.workers)]
        if state["stage"]=="calibrate" and state["spent_seconds"]<budget:
            if list(runs.iterdir()):
                folder=run_folder(runs);_,step,batches=latest_checkpoint(folder)
                resume=["--resume",str(folder)]
            else: step,batches,resume=0,0,[]
            if step<args.calibration_steps:
                cmd=common+["--override","PHASE_1_DURATION=1000000000","--max_steps",str(args.calibration_steps),
                            "--save_every",str(max(10,args.calibration_steps//5)),"--val_every","2500"]+resume
                status,_=child(cmd,state,statepath,budget,"calibrate")
                if status!="normal":
                    print("Calibration paused/budget reached; rerun same command to resume if budget remains.");return
            folder=run_folder(runs);ck,step,batches=latest_checkpoint(folder)
            if step<args.calibration_steps: raise RuntimeError("Calibration did not reach planned optimizer steps")
            state["schedule"]=phase_schedule(batches,state["calibration_seconds"],budget,args.phase1_share,args.phase1_batches)
            state["stage"]="main";state["calibration_checkpoint"]=str(ck)
            json_write(statepath,state);print("Codec phase schedule",json.dumps(state["schedule"]),flush=True)
        if state["stage"]=="main" and state["spent_seconds"]<budget:
            folder=run_folder(runs)
            p=state["schedule"]["phase1_batches"]
            cmd=common+["--override",f"PHASE_1_DURATION={p}","--max_steps","6000000",
                        "--save_every","5000","--val_every","2500","--resume",str(folder)]
            status,_=child(cmd,state,statepath,budget,"main")
            if status in ("budget","normal"): state["stage"]="done"
        if state["spent_seconds"]>=budget: state["stage"]="done"
        if list(runs.iterdir()):
            folder=run_folder(runs);ck,step,batches=latest_checkpoint(folder)
            state.update(checkpoint=str(ck),checkpoint_sha=sha(ck),global_step=step,training_batches=batches)
            if "schedule" in state:
                state["adversarial_phase_reached"]=batches>state["schedule"]["phase1_batches"]
        json_write(statepath,state)
        print(json.dumps({k:v for k,v in state.items() if k!="settings"},indent=2))
        if state.get("adversarial_phase_reached") is False and state["stage"]=="done":
            print("WARNING: phase 2 was not reached; do not treat this codec as high-quality.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db",required=True);p.add_argument("--out",required=True)
    p.add_argument("--hours",type=float,default=120);p.add_argument("--calibration-steps",type=int,default=500)
    p.add_argument("--phase1-share",type=float,default=.4);p.add_argument("--phase1-batches",type=int)
    p.add_argument("--batch",type=int,default=4);p.add_argument("--workers",type=int,default=-1)
    p.add_argument("--device",default="cuda:0");p.add_argument("--name",default="artist48k_world")
    p.add_argument("--rave-bin",default="rave")
    run(p.parse_args())


if __name__=="__main__": main()
