"""Measure real-cache training fit and throughput before the multi-day run.

Small bounded training benchmark (not a learned ASMR checkpoint).
Uses the longest available training context, actual architecture, BF16,
AdamW and EMA. Batch size may be reduced on CUDA OOM, never context length.
"""
import argparse
import copy
import gc
import json
import random
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from .data import Codec,sha,json_write
from .model import Flow,flow_loss
from .run import Corpus,cfg,provenance,MAX_EVENTS


def hardware(device):
    info=dict(device=str(device),torch=torch.__version__,cuda=torch.version.cuda)
    if device.type=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA requested but unavailable; install matching CUDA PyTorch")
        if not torch.cuda.is_bf16_supported(): raise RuntimeError("This CUDA device does not support the BF16 training path")
        p=torch.cuda.get_device_properties(device)
        info.update(name=p.name,total_bytes=p.total_memory,capability=list(torch.cuda.get_device_capability(device)))
    else:
        info.update(name="CPU",threads=torch.get_num_threads())
    return info


def sync(device):
    if device.type=="cuda": torch.cuda.synchronize(device)


def _trial(ds,kind,batch,device,steps,warmup):
    if device.type=="cuda": torch.cuda.reset_peak_memory_stats(device)
    net=Flow(**cfg(kind,ds.d)).to(device)
    ema=copy.deepcopy(net).eval().requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4,weight_decay=.01)
    rng=random.Random(1777)
    durations=[]
    loss_value=None
    seq=None;mem=None
    for step in range(warmup+steps):
        sync(device);start=time.monotonic()
        # Include CPU sampling and transfer, as in actual training.
        b=ds.batch(kind,batch,rng,device,full_session=True)
        seq=b[0].shape[1];mem=b[2].shape[1]
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type,dtype=torch.bfloat16,enabled=device.type=="cuda"):
            loss=flow_loss(net,b)
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite preflight loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),.01)
        sync(device)
        elapsed=time.monotonic()-start
        loss_value=float(loss.detach())
        if step>=warmup: durations.append(elapsed)
    result=dict(batch=batch,sequence_frames=seq,memory_frames=mem,parameters=sum(p.numel() for p in net.parameters()),
                measured_steps=steps,seconds_per_step_median=statistics.median(durations),
                seconds_per_step_max=max(durations),last_loss=loss_value)
    if device.type=="cuda":
        result.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return result


def profile(cache,codec_path,device="cuda",render_batch=4,steps=3,warmup=1):
    if render_batch<1 or not 1<=steps<=20 or not 1<=warmup<=5:
        raise ValueError("Invalid bounded preflight settings")
    device=torch.device(device);info=hardware(device)
    root=Path(cache);d=provenance(root)
    if sha(codec_path)!=d["spec"]["codec"]: raise ValueError("Codec differs from cache")
    torch.manual_seed(123);torch.set_float32_matmul_precision("high")
    # A real export (not a mock) must load and produce valid 48k stereo on user hardware.
    codec=Codec(codec_path,str(device),d["spec"]["hop"],d["spec"]["margin"])
    latent_dim=codec.dim
    if latent_dim!=d["latent_dim"]: raise ValueError("Codec latent dimension differs from cache")
    del codec
    gc.collect()
    if device.type=="cuda": torch.cuda.empty_cache()
    ds=Corpus(root,"train")
    # Exercise the longest sequence, not a convenient short recording.
    longest=max(range(len(ds.data)),key=lambda i:len(ds.data[i][0]))
    ds.weights=[float(i==longest) for i in range(len(ds.data))]
    result=dict(version=1,dataset=sha(root/"dataset.json"),codec=d["spec"]["codec"],hardware=info,
                requested_render_batch=render_batch,plan_dim=d["plan_dim"],latent_dim=latent_dim,
                max_supported_events=min(MAX_EVENTS,len(ds.data[longest][0])),stages={},
                note="Short measured fit/throughput check, not sustained throughput, training convergence or listening quality")
    for kind,initial,hours in (("macro",4,6),("event",1,6),("render",render_batch,168)):
        batch=initial
        while True:
            oom=False
            try:
                stage=_trial(ds,kind,batch,device,steps,warmup)
            except torch.cuda.OutOfMemoryError:
                if device.type!="cuda" or batch==1: raise
                oom=True
            finally:
                gc.collect()
                if device.type=="cuda": torch.cuda.empty_cache()
            if not oom: break
            batch=max(1,batch//2)
            print(f"{kind}: CUDA OOM, retrying batch={batch} without shortening context",flush=True)
        stage["illustrative_steps_in_default_budget"]=int(hours*3600/stage["seconds_per_step_median"])
        result["stages"][kind]=stage
        print("preflight",kind,json.dumps(stage),flush=True)
    return result


def verify_report(report,cache,codec,device,render_batch):
    if (report.get("version")!=1 or report.get("dataset")!=sha(Path(cache)/"dataset.json") or report.get("codec")!=sha(codec)
        or report.get("hardware")!=hardware(torch.device(device)) or report.get("requested_render_batch")!=render_batch):
        raise ValueError("Preflight report is for different data, codec, hardware or requested batch")
    for kind in ("macro","event","render"):
        if report["stages"][kind]["batch"]<1: raise ValueError("Invalid preflight batch")
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("cache","codec","out"): p.add_argument("--"+k,required=True)
    p.add_argument("--device",default="cuda");p.add_argument("--renderer-batch",type=int,default=4)
    p.add_argument("--steps",type=int,default=3);p.add_argument("--warmup",type=int,default=1)
    a=p.parse_args();out=Path(a.out)
    if out.exists(): raise FileExistsError("Choose a new preflight report")
    out.parent.mkdir(parents=True,exist_ok=True)
    r=profile(a.cache,a.codec,a.device,a.renderer_batch,a.steps,a.warmup)
    json_write(out,r);print("preflight report:",out)


if __name__=="__main__": main()
