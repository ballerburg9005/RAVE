"""Controlled adversarial follow-up to a deterministic HQ capacity test.

Freeze encoder, keep source windows and noise-free decoding identical.
Do not convert the diagnostic checkpoint into a production codec.
"""
import argparse
import math
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import asmr
from hq_codec import RATIOS
from refinement import HQCritic, refine_update
from previews import choose_clips
from evaluation import audio_metrics
from codec_audit import microtransient_metrics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache");p.add_argument("output");p.add_argument("--codec",required=True)
    p.add_argument("--minutes",type=float,default=30)
    p.add_argument("--steps",type=int);p.add_argument("--every",type=int,default=250)
    p.add_argument("--warmup",type=int,default=100)
    p.add_argument("--critic-width",type=int,default=96)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--adv-weight",type=float,default=1.)
    p.add_argument("--fm-weight",type=float,default=20.)
    p.add_argument("--discriminator-every",type=int,default=4)
    p.add_argument("--batch",type=int,default=1)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    a=p.parse_args()
    if min(a.minutes,a.every,a.critic_width,a.lr,a.discriminator_every,a.batch)<=0 or a.warmup<0 or (a.steps is not None and a.steps<=0) or min(a.adv_weight,a.fm_weight)<0:
        p.error("Invalid training budget or settings")
    source=Path(a.codec);out=Path(a.output);state=out/"refinement-state.pt"
    if a.resume and not state.exists():raise ValueError("No saved refinement")
    if not a.resume and out.exists() and any(out.iterdir()):raise ValueError("Use new output directory or --resume")
    parent=asmr.file_hash(source)
    ck=torch.load(source,map_location="cpu",weights_only=True)
    if "settings" not in ck or not ck.get("reports") or ck.get("step",0)<1:
        raise ValueError("Expected a completed capacity-test state")
    if asmr.file_hash(source)!=parent:raise ValueError("Source changed during load")
    settings=ck["settings"];m,fingerprint=asmr.manifest(a.cache,"pcm-v1")
    if settings["cache"]!=fingerprint:raise ValueError("Use original PCM cache")
    seed=settings["seed"];torch.manual_seed(seed+777)
    torch.set_float32_matmul_precision("high")
    ae=asmr.build_codec(settings["config"]).to(a.device)
    ae.load_state_dict(ck["model"]);ae.eval()
    if not getattr(ae,"fidelity",False):raise ValueError("Requires HQ fidelity codec")
    asmr.geometry(ae.sr,ae.hop,ae.dim)
    alignment=16*math.prod(RATIOS[ae.sr])
    n=math.ceil(settings["seconds"]*ae.sr/alignment)*alignment
    score_n=math.floor(settings["score_seconds"]*ae.sr/alignment)*alignment
    center=slice((n-score_n)//2,(n+score_n)//2)
    # Reconstruct exact original PCM windows from saved file/offset metadata.
    rows={r["file"]:r for r in m["entries"]}
    selected=[]
    for info in ck["reports"][0]["clips"]:
        row=rows[info["file"]]
        offset=info["offset_samples"]-row["offset_samples"]
        pcm=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        if offset<0 or offset+n>pcm.shape[-1] or row["source"]!=info["source"]:
            raise ValueError("Saved excerpt no longer matches PCM cache")
        selected.append((np.array(pcm[:,offset:offset+n],dtype=np.float32),info))
    _,held=asmr.split_entries(m["entries"],n,seed)
    val=choose_clips(a.cache,held,n,min(2,len({r["source"] for r in held})),seed+978)
    parent_step=ck["step"];del ck
    ae.requires_grad_(False);ae.decoder.requires_grad_(True)
    # Noise branch remains disabled throughout; the new variables are
    # adversarial and feature matching gradients, not stochastic excitation.
    critic=HQCritic(a.critic_width,ae.sr,True).to(a.device)
    lossfn=asmr.build_loss(ae)
    opt_g=torch.optim.AdamW(ae.decoder.parameters(),lr=a.lr,betas=(.8,.99))
    opt_d=torch.optim.AdamW(critic.parameters(),lr=a.lr,betas=(.8,.99))
    train=torch.from_numpy(np.stack([x for x,_ in selected]))
    rng=random.Random(seed+778)
    cfg=dict(parent=parent,cache=fingerprint,batch=a.batch,warmup=a.warmup,lr=a.lr,critic_width=a.critic_width,
        adv_weight=a.adv_weight,fm_weight=a.fm_weight,discriminator_every=a.discriminator_every)
    out.mkdir(parents=True,exist_ok=True)
    step=0;reports=[];elapsed_before=0.
    if a.resume:
        saved=torch.load(state,map_location="cpu",weights_only=True)
        if saved["settings"]!=cfg:raise ValueError("Resume requires identical settings and parent")
        ae.decoder.load_state_dict(saved["decoder"]);critic.load_state_dict(saved["critic"])
        opt_g.load_state_dict(saved["optimizer_g"]);opt_d.load_state_dict(saved["optimizer_d"])
        rng.setstate(saved["rng"]);step=saved["step"];reports=saved["reports"];elapsed_before=saved["elapsed_seconds"]
        torch.set_rng_state(saved["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(saved["cuda_rng"],a.device)
        del saved
    start=time.monotonic()
    def save():
        asmr.save_checkpoint(state,dict(kind="capacity-refinement-v1",settings=cfg,step=step,
            decoder=ae.decoder.state_dict(),critic=critic.state_dict(),optimizer_g=opt_g.state_dict(),
            optimizer_d=opt_d.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None,
            reports=reports,elapsed_seconds=elapsed_before+time.monotonic()-start))
    @torch.no_grad()
    def snapshot(stats):
        ae.eval()
        result=[]
        for name,cohort in [("clip",selected),("heldout",val)]:
            for i,(pcm,info) in enumerate(cohort):
                x=torch.from_numpy(pcm[None]).to(a.device)
                y=ae.decode(ae.encode(x),noise=False)[0,:,center].cpu().numpy().T
                ref=pcm[:,center].T
                tag=f"{name}-{i+1:02d}"
                if step==0:asmr.write_audio(out/(tag+".reference.wav"),ref)
                asmr.write_audio(out/(tag+f".step-{step}.wav"),y)
                result.append(dict(label=tag,source=info["source"],metrics=audio_metrics(ref,y,ae.sr),
                                   microtransient=microtransient_metrics(ref,y,ae.sr)))
        reports.append(dict(step=step,stats=stats,clips=result))
        asmr.atomic_json(out/"report.json",dict(parent_step=parent_step,settings=cfg,
            diagnostic=True,noise=False,reports=reports))
        save()
    if step==0:snapshot({})
    print(f"Frozen encoder, {len(selected)} identical capacity excerpts, {len(val)} held-out excerpts; {a.warmup} critic warmup updates; parent step {parent_step}",flush=True)
    stop,previous=asmr.stop_handler()
    stats={};last_snapshot=time.monotonic();last_report=last_snapshot
    try:
        while (a.steps is None or step<a.steps) and time.monotonic()-start<a.minutes*60 and not stop[0]:
            x=train[[rng.randrange(len(train)) for _ in range(a.batch)]].to(a.device)
            stats=refine_update(ae,critic,x,opt_g,opt_d,lossfn,a.adv_weight,a.fm_weight,
                step>=a.warmup,step<a.warmup or (step-a.warmup)%a.discriminator_every==0,decode_noise=False)
            step+=1
            now=time.monotonic()
            if now-last_report>=10:
                print(f"step {step} | generator updates {max(0,step-a.warmup)} | {now-start:.1f}s | {stats}",flush=True);last_report=now
            if step%a.every==0 or now-last_snapshot>=300:
                snapshot(stats);last_snapshot=time.monotonic()
        if reports[-1]["step"]!=step:snapshot(stats)
        save()
    finally:signal.signal(signal.SIGINT,previous)
    if asmr.file_hash(source)!=parent:raise RuntimeError("Source checkpoint changed")
    print(f"Diagnostic saved at step {step}, {max(0,step-a.warmup)} generator updates; compare step-0 and later WAVs.",flush=True)


if __name__=="__main__":
    main()
