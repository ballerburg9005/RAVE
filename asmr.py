"""Offline ASMR experiment: stereo codec cache, long-context flow prior and feedback."""
import argparse
import hashlib
import json
import math
import random
import subprocess
import time
import shutil
import sys
import signal
import platform
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from codec import Codec, AudioLoss, SpatialLoss
from hq_codec import HQCodec, HQAudioLoss, augment_stereo
from artifacts import profile, codec_roundtrip
from progress import Progress
from monitor import Monitor
from evaluation import audio_metrics, latent_report
from listener import listen
from prior_utils import EMA, flow_times, validate_flow, temporal_features, validate_history, shuffle_older_prefix
from flow_transformer import FlowTransformer
from previews import choose_clips
from acoustic_diagnostics import diagnose_pair
from codec_audit import quick_probe, latent_oracle, synthetic_suite, transient_fingerprint, microtransient_metrics
from latent_probe import analyze as analyze_latent_readout
from refinement import MultiScaleCritic, HQCritic, refine_update
import torch.nn.functional as F

SR, HOP, DIM = 12000, 512, 32  # preview defaults; manifests/checkpoints set runtime geometry
EXT = {".wav", ".flac", ".mp3", ".opus", ".ogg", ".m4a", ".aac",
       ".webm", ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".wma", ".aiff"}


def frames(seconds):
    return max(1, math.ceil(seconds * SR / HOP))


def geometry(sr,hop,dim):
    global SR,HOP,DIM
    SR,HOP,DIM=sr,hop,dim


def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def build_codec(config):
    if config.get("architecture")=="progressive":
        from progressive_codec import ProgressiveCodec
        return ProgressiveCodec(**config)
    return HQCodec(**config) if config.get("architecture")=="hq" else Codec(**config)


def build_loss(ae):
    return (HQAudioLoss(ae) if isinstance(ae,HQCodec) else AudioLoss(ae.sr)).to(next(ae.parameters()).device)


def codec_config(a,sr):
    if a.architecture=="hq":
        fidelity=getattr(a,"fidelity",False)
        config=dict(sr=sr,width=a.width or (96 if fidelity else 48),dim=a.dim or (128 if fidelity else 64),depth=a.depth or 3,architecture="hq",upsample=a.upsample or ("transpose" if fidelity else "resize"))
        if fidelity:config["fidelity"]=True
        multiplier=getattr(a,"latent_rate_multiplier",None) or (2 if fidelity else 1)
        if multiplier!=1:config["latent_rate_multiplier"]=multiplier
        if a.noise_coherence!="real":config["noise_coherence"]=a.noise_coherence
        transient_dim=getattr(a,"transient_dim",0) or 0
        if transient_dim:config.update(transient_dim=transient_dim,transient_stride=a.transient_stride or 64)
        profile=getattr(a,"loss_profile",None) or ("fidelity-v3" if transient_dim else ("fidelity-v2" if fidelity else "physical"))
        if profile!="legacy":config["loss_profile"]=profile
        path=getattr(a,"signal_path",None) or ("full" if fidelity else "scaled")
        if path!="legacy":config["signal_path"]=path
        return config
    return dict(sr=sr,width=a.width or 16,dim=a.dim or 32,depth=a.depth or 2)


def load_codec(path,device):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck.get("kind")!="rave-offline-v1" or ck["step"]<1:
        raise ValueError("Expected a trained ASMR codec checkpoint")
    ae=build_codec(ck["config"]).to(device)
    ae.load_state_dict(ck["model"])
    if isinstance(ae,HQCodec):
        ae.structure_only=ck.get("structure_only",False)
        ae.stochastic_scale=float(ck.get("stochastic_scale",1.))
    geometry(ae.sr,ae.hop,ae.dim)
    return ae.eval()


def probe(path):
    raw = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams",
        "a:0", "-show_entries", "stream=channels,codec_name,sample_rate,bit_rate",
        "-of", "json", str(path)])
    streams = json.loads(raw)["streams"]
    if not streams:
        raise ValueError(f"No audio stream: {path}")
    return streams[0]


def audio_chunks(path, size, allow_mono=False):
    meta = probe(path)
    if meta["channels"] != 2 and not (allow_mono and meta["channels"] == 1):
        raise ValueError(f"Expected stereo, found {meta['channels']} channels: {path}")
    # For explicitly allowed mono, duplicate without pan-law attenuation.
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
           "-map", "0:a:0", "-vn"]
    if meta["channels"] == 1:
        cmd += ["-af", "pan=stereo|c0=c0|c1=c0"]
    cmd += ["-ac", "2", "-ar", str(SR), "-f", "f32le", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as p:
        try:
            while True:
                raw = p.stdout.read(size * 8)
                if not raw:
                    break
                if len(raw) % 8:
                    raise RuntimeError(f"Truncated stereo PCM: {path}")
                x = np.frombuffer(raw, dtype="<f4").reshape(-1, 2).T.copy()
                yield torch.from_numpy(x), meta
            if p.wait():
                raise RuntimeError(f"FFmpeg failed: {path}")
        finally:
            # The consumer may deliberately read only a prefix. Close the pipe
            # before waiting: FFmpeg can otherwise block trying to flush PCM
            # into a full pipe during graceful SIGTERM shutdown.
            p.stdout.close()
            if p.poll() is None:
                p.kill()
            p.wait(timeout=5)


@torch.inference_mode()
def encode(ae, x):
    n = x.shape[-1] // HOP
    if not n:
        raise ValueError("Audio shorter than one codec frame")
    z = ae.encode(x[None, :, :n * HOP].to(next(ae.parameters()).device))
    if tuple(z.shape) != (1, DIM, n):
        raise RuntimeError(f"Unexpected codec shape {tuple(z.shape)}, expected (1,{DIM},{n})")
    if not torch.isfinite(z).all():
        raise RuntimeError("Nonfinite codec latents")
    return z[0].float().cpu().numpy()


@torch.inference_mode()
def decode(ae, z, offset=0):
    tensor=torch.as_tensor(z,dtype=torch.float32,device=next(ae.parameters()).device)[None]
    x=ae.decode(tensor,offset=offset,noise=not getattr(ae,"structure_only",False)) if isinstance(ae,HQCodec) else ae.decode(tensor)
    if x.ndim != 3 or x.shape[:2] != (1, 2) or not torch.isfinite(x).all():
        raise RuntimeError(f"Invalid decoder output {tuple(x.shape)}")
    return x[0].float().cpu().numpy().T


def encode_blocks(ae,x,block_seconds=10):
    n=x.shape[-1]//HOP
    if n<1: raise ValueError("Audio too short")
    block=frames(block_seconds)
    context=max(64,getattr(ae,"context_frames",64))
    parts=[]
    for i in range(0,n,block):
        lo=max(0,i-context); hi=min(n,i+block+context)
        z=encode(ae,torch.as_tensor(np.array(x[:,lo*HOP:hi*HOP],copy=True)))
        parts.append(z[:,i-lo:min(n,i+block)-lo])
    return np.concatenate(parts,axis=1)


def decode_blocks(ae,z,block_seconds=10):
    n=z.shape[-1]
    block=frames(block_seconds)
    context=max(64,getattr(ae,"context_frames",64))
    parts=[]
    for i in range(0,n,block):
        lo=max(0,i-context);hi=min(n,i+block+context)
        y=decode(ae,z[:,lo:hi],offset=lo)
        parts.append(y[(i-lo)*HOP:(min(n,i+block)-lo)*HOP])
    return np.concatenate(parts,axis=0)


def write_audio(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Float WAV retains quiet details and makes clipping visible, not hidden.
    tmp=path.with_suffix(path.suffix+".tmp")
    sf.write(str(tmp), x, SR, subtype="FLOAT", format="WAV")
    tmp.replace(path)
    print(f"{path}: {len(x)/SR:.2f}s, peak={np.abs(x).max():.4f}", flush=True)


def atomic_json(path, data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def reconstruct(a):
    ae = load_codec(a.codec,a.device)
    chunks = audio_chunks(a.input, frames(a.seconds) * HOP, a.allow_mono)
    try:
        x, _ = next(chunks)
    finally:
        chunks.close()
    z = encode_blocks(ae, x.numpy())
    y = decode_blocks(ae, z)
    n = min(len(y), x.shape[-1], round(a.seconds * SR))
    write_audio(a.output, y[:n])
    original = Path(a.output).with_suffix(".reference.wav")
    write_audio(original, x.T.numpy()[:n])


def ingest(a):
    geometry(a.rate,1,2)
    root,out=Path(a.input).resolve(),Path(a.cache)
    if not root.is_dir() or (out.exists() and any(out.iterdir())):
        raise ValueError("Need input directory and empty cache")
    out.mkdir(parents=True,exist_ok=True)
    paths=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    random.Random(a.seed).shuffle(paths)
    entries,accepted=[],0
    size=round(a.chunk_seconds*SR)
    if size<SR: raise ValueError("Chunk duration must be at least one second")
    if a.max_file_minutes: size=min(size,round(a.max_file_minutes*60*SR))
    available=shutil.disk_usage(out).free
    print(f"Free disk: {available/2**30:.1f} GiB; PCM cost {SR*8*3600/2**30:.3f} GiB per audio hour",flush=True)
    for path in paths:
        if a.limit and accepted>=a.limit: break
        source=str(path.relative_to(root))
        key=hashlib.sha256(source.encode()).hexdigest()[:20]
        staged=[]
        try:
            chunks=audio_chunks(path,size,a.allow_mono)
            try:
                for i,(x,meta) in enumerate(chunks):
                    if a.max_file_minutes:
                        remaining=round(a.max_file_minutes*60*SR)-i*size
                        if remaining<=0: break
                        x=x[:,:remaining]
                    if x.shape[-1]<SR: continue
                    if not torch.isfinite(x).all(): raise ValueError("Nonfinite audio")
                    name=f"{key}-{i:05d}.npy"
                    q=profile(x.numpy(),SR)
                    np.save(out/name,x.numpy())
                    staged.append(dict(file=name,source=source,offset_samples=i*size,frames=x.shape[-1],audio=meta,profile=q))
                    if a.max_file_minutes and (i*size+x.shape[-1])>=round(a.max_file_minutes*60*SR): break
            finally:
                chunks.close()
        except (ValueError,subprocess.CalledProcessError,RuntimeError) as e:
            for row in staged: (out/row["file"]).unlink()
            print(f"Skipped {source}: {e}",flush=True)
            continue
        if staged:
            entries.extend(staged);accepted+=1
            print(f"{accepted}: {source} ({len(staged)} chunks)",flush=True)
    if not entries: raise ValueError("No usable recordings")
    atomic_json(out/"manifest.json",dict(kind="pcm-v1",sample_rate=SR,hop=1,dim=2,entries=entries))


def manifest(cache,kind):
    raw=(Path(cache)/"manifest.json").read_bytes()
    m=json.loads(raw)
    if m.get("kind")!=kind: raise ValueError(f"Expected {kind} cache")
    return m,hashlib.sha256(raw).hexdigest()


def analyze(a):
    m,_=manifest(a.cache,"pcm-v1")
    report=[]
    for row in m["entries"]:
        q=row.get("profile")
        if q is None:
            q=profile(np.load(Path(a.cache)/row["file"],mmap_mode="r"),m["sample_rate"])
        report.append(dict(source=row["source"],offset_samples=row["offset_samples"],audio=row["audio"],**q))
    atomic_json(Path(a.output),dict(sample_rate=m["sample_rate"],chunks=report))
    print(f"Saved {len(report)} chunk profiles; rolloff is not a proven codec cutoff")


def degrade(a):
    m,fingerprint=manifest(a.cache,"pcm-v1")
    out=Path(a.output)
    if out.exists() and any(out.iterdir()): raise ValueError("Use empty degradation cache")
    out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(a.seed)
    rows=[]
    for row in m["entries"]:
        x=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        kbps=rng.choice(a.bitrates)
        codec=rng.choice(a.codecs) if len(a.codecs)>1 else a.codecs[0]
        y=codec_roundtrip(x,m["sample_rate"],kbps,codec)
        np.save(out/row["file"],y)
        rows.append(dict(file=row["file"],kbps=kbps,codec=codec,frames=row["frames"]))
        print(f"{row['file']}: {codec} {kbps} kbps",flush=True)
    atomic_json(out/"manifest.json",dict(kind="degradation-v1",source_cache=fingerprint,entries=rows,
        sample_rate=m["sample_rate"],codecs=a.codecs,seed=a.seed))


def check_checkpoint(a):
    exists=Path(a.checkpoint).exists()
    if exists and not a.resume:
        raise ValueError("Checkpoint already exists: use --resume or a new filename")
    if a.resume and not exists:
        raise ValueError("--resume requires an existing checkpoint")


def append_log(path,data):
    path=Path(path).with_suffix(".metrics.jsonl")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a") as f: f.write(json.dumps(data,allow_nan=False)+"\n")


def stop_handler():
    # Finish current optimizer update, then save. Second Ctrl-C interrupts.
    stop=[False]
    previous=signal.getsignal(signal.SIGINT)
    def handler(sig,frame):
        if stop[0]: raise KeyboardInterrupt
        stop[0]=True
        print("Stopping after current update and saving checkpoint...",flush=True)
    signal.signal(signal.SIGINT,handler)
    return stop,previous


def doctor(a):
    from codec import RATIOS
    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | CUDA build {torch.version.cuda}")
    for exe in ("ffmpeg","ffprobe"):
        if not shutil.which(exe): raise RuntimeError(f"{exe} missing from PATH")
        print(subprocess.check_output([exe,"-version"],text=True).splitlines()[0])
    if a.device.startswith("cuda"):
        if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable: install a CUDA-enabled PyTorch wheel and check driver")
        p=torch.cuda.get_device_properties(a.device)
        print(f"GPU: {p.name}, {p.total_memory/2**30:.2f} GiB, BF16={torch.cuda.is_bf16_supported()}")
    else:
        print("CPU diagnostic only; not a GPU training-speed test")
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("high")
    ae=build_codec(codec_config(a,a.rate)).to(a.device)
    geometry(ae.sr,ae.hop,ae.dim)
    n=frames(a.crop if a.crop is not None else (4. if isinstance(ae,HQCodec) else 1.3))*HOP
    codec_crop=n
    real_windows=None
    if a.cache:
        m,_=manifest(a.cache,"pcm-v1")
        if m["sample_rate"]!=a.rate:raise ValueError("Cache rate differs from --rate")
        tr,va=split_entries(m["entries"],n,42)
        real_windows=Windows(a.cache,tr,n,43)
    if isinstance(ae,HQCodec) and n<2*ae.valid_margin+SR//4:
        raise ValueError(f"HQ crop too short: need {(2*ae.valid_margin+SR//4)/SR:.2f}s or more")
    # Distinct stereo signals with transients, not an ASMR quality benchmark.
    x=torch.randn(a.batch,2,n,device=a.device)*.03
    lossfn=build_loss(ae)
    opt=torch.optim.AdamW(ae.parameters(),lr=1e-4 if isinstance(ae,HQCodec) else 3e-4)
    beta=.005 if isinstance(ae,HQCodec) else 1e-4
    if a.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(a.device)
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    def sync():
        if a.device.startswith("cuda"): torch.cuda.synchronize(a.device)
    def codec_step(real=False):
        data=real_windows.batch(a.batch).transpose(1,2).contiguous().to(a.device) if real else x
        if isinstance(ae,HQCodec):data,_=augment_stereo(data,data)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
            y,kl=ae(data,structure_only=a.structure_only) if isinstance(ae,HQCodec) else ae(data)
        loss=lossfn(data,y)+(0. if a.structure_only else beta)*kl
        if y.shape!=data.shape or not torch.isfinite(loss): raise RuntimeError("Codec shape/finite check failed")
        loss.backward()
        nn.utils.clip_grad_norm_(ae.parameters(),5,error_if_nonfinite=True)
        opt.step()
    for _ in range(2): codec_step()
    sync();start=time.monotonic()
    for _ in range(a.steps): codec_step()
    sync();rate=a.steps/max(time.monotonic()-start,1e-6)
    print(f"Codec: {sum(p.numel() for p in ae.parameters()):,} params; {rate:.2f} synthetic steps/s; estimated {rate*10800:,.0f} updates in 3h (excludes data/checkpoints)")
    if a.device.startswith("cuda"): print(f"Codec peak allocated VRAM: {torch.cuda.max_memory_allocated(a.device)/2**30:.2f} GiB")
    if real_windows is not None:
        for _ in range(2):codec_step(True)
        sync();start=time.monotonic()
        for _ in range(a.steps):codec_step(True)
        sync();rate=a.steps/max(time.monotonic()-start,1e-6)
        print(f"Real PCM codec: {rate:.2f} steps/s; {rate*a.batch:.1f} crops/s including disk sampling and transfers",flush=True)
    if a.phase2:
        del opt
        ae.eval().requires_grad_(False);ae.decoder.requires_grad_(True)
        fidelity=getattr(ae,"fidelity",False)
        cw=a.critic_width or (96 if fidelity else 16)
        critic=(HQCritic(cw,SR,fidelity) if isinstance(ae,HQCodec) else MultiScaleCritic(cw)).to(a.device)
        g=torch.optim.AdamW(ae.decoder.parameters(),lr=1e-4);d=torch.optim.AdamW(critic.parameters(),lr=1e-4)
        if a.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(a.device)
        def adversarial_step():
            data=real_windows.batch(a.batch).transpose(1,2).contiguous().to(a.device) if real_windows is not None else x
            refine_update(ae,critic,data,g,d,lossfn,1. if fidelity else .1,20. if fidelity else (5. if isinstance(ae,HQCodec) else 1.))
        adversarial_step();sync();start=time.monotonic()
        for _ in range(a.steps):adversarial_step()
        sync();rate=a.steps/max(time.monotonic()-start,1e-6)
        print(f"Phase 2: {rate:.2f} steps/s (D and G each step)",flush=True)
        if a.device.startswith("cuda"):print(f"Phase 2 peak allocated VRAM: {torch.cuda.max_memory_allocated(a.device)/2**30:.2f} GiB")
        del critic,g,d
    else:del opt
    del ae,lossfn,x
    if a.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(a.device)
    arch=a.prior_arch or ("dit" if a.architecture=="hq" else "legacy")
    model=build_prior(prior_config(arch,a.prior_width,a.prior_layers,DIM,a.patch,True)).to(a.device)
    n=math.ceil(frames(a.context)/a.patch)*a.patch
    x=torch.randn(a.prior_batch,n,DIM,device=a.device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    def prior_step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
            loss=flow_loss(model,x)
        if not torch.isfinite(loss): raise RuntimeError("Prior finite check failed")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
        opt.step()
    for _ in range(2): prior_step()
    sync();start=time.monotonic()
    for _ in range(a.steps): prior_step()
    sync();rate=a.steps/max(time.monotonic()-start,1e-6)
    print(f"Prior: {sum(p.numel() for p in model.parameters()):,} params; {n} frames; {n//a.patch} tokens; {rate:.2f} synthetic steps/s; estimated {rate*5400:,.0f} updates in 90min")
    if a.device.startswith("cuda"): print(f"Prior peak allocated VRAM: {torch.cuda.max_memory_allocated(a.device)/2**30:.2f} GiB")
    if a.cache:
        m,_=manifest(a.cache,"pcm-v1")
        if m["sample_rate"]!=a.rate: raise ValueError("Cache rate differs from --rate")
        tr,va=split_entries(m["entries"],codec_crop,42)
        holdout={r["source"] for r in va}
        # prior needs patch-aligned windows within individual cached chunks.
        need=math.ceil(frames(a.context)/a.patch)*a.patch*HOP
        pt,pv=split_entries(m["entries"],need,42,holdout)
        for row in m["entries"]:
            x=np.load(Path(a.cache)/row["file"],mmap_mode="r")
            if x.shape!=(2,row["frames"]): raise ValueError("Invalid PCM shape: "+row["file"])
        print(f"Corpus: {sum(r['frames'] for r in m['entries'])/SR/3600:.2f} hours; {len({r['source'] for r in pt})} train / {len({r['source'] for r in pv})} held-out recordings usable for prior")
    print("Preflight passed. This measures engineering throughput, not ASMR quality.")


def panel_selection(a,va,step,n):
    # Explicit legacy flags remain usable for small experiments and CI.
    # Default: all three excerpts remain fixed across checkpoints.
    plan=([(3., "fixed"),(6., "fixed"),(12., "fixed")]
          if a.audio_seconds is None and a.audio_clips is None and a.rotating_clips is None
          else [(a.audio_seconds or 3., "anchors")]*(a.audio_clips if a.audio_clips is not None else 1)
             + [(a.audio_seconds or 6., "rotating")]*(a.rotating_clips if a.rotating_clips is not None else 0))
    result=[];used=set()
    for i,(seconds,kind) in enumerate(plan):
        length=frames(seconds)*HOP
        # Fixed anchor must be selected independently of current step.
        seed=a.seed+17+i*101 if kind!="rotating" else a.seed+1709+step+i*101
        choices=[r for r in va if r["source"] not in used and r["frames"]>=length]
        if not choices: choices=[r for r in va if r["frames"]>=length]
        if not choices:
            # Tiny synthetic datasets cannot supply the requested duration.
            length=min(length,max(r["frames"]//HOP*HOP for r in va))
            choices=[r for r in va if r["frames"]>=length and r["source"] not in used] or va
        picks=choose_clips(a.cache,choices,length,1,seed)
        if not picks: continue
        audio,meta=picks[0];used.add(meta["source"])
        result.append((kind,seconds,audio,meta))
    return result


def pinned_panel(a,va,out):
    """Reconstruct the exact original PCM windows from a previous panel.
    Preserve the extra partial-hop context used during its original encoding.
    Never silently substitute a different reference if a pin is invalid."""
    pin=out/"preview-pinned.json"
    requested=getattr(a,"preview_from_step",None)
    if requested is not None:
        path=out/"panels"/f"step-{requested}.json"
        if not path.is_file(): raise ValueError(f"Cannot pin: missing {path}")
        data=json.loads(path.read_text())
    elif pin.is_file():
        data=json.loads(pin.read_text())
    else: return None
    if data.get("sample_rate")!=SR or data.get("hop")!=HOP:
        raise ValueError("Pinned preview geometry differs from current codec")
    rows={(r["source"],r["file"]):r for r in va}
    result=[]
    for clip in data["clips"]:
        row=rows.get((clip["source"],clip["file"]))
        if row is None: raise ValueError("Pinned preview source is absent from held-out cache")
        offset=clip["offset_samples"]-row["offset_samples"]
        length=round(clip["seconds"]*SR)
        padded=(length+HOP-1)//HOP*HOP
        pcm=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        if offset<0 or offset+padded>pcm.shape[-1] or length<1:
            raise ValueError("Pinned preview interval is outside original PCM")
        audio=np.array(pcm[:,offset:offset+padded],dtype=np.float32)
        # Existing step-specific reference is authoritative: check exact
        # samples before reusing an old excerpt, if the WAV is still present.
        ref=out/clip["reference"]
        if ref.exists():
            old,rate=sf.read(ref,always_2d=True,dtype="float32")
            if rate!=SR or old.shape!=(length,2) or not np.array_equal(old,audio[:,:length].T):
                raise ValueError(f"Pinned preview does not match its original reference: {ref}")
        meta={k:clip[k] for k in ("source","file","offset_samples","rms","side_ratio","dynamics") if k in clip}
        result.append(("fixed",length/SR,audio,meta))
    if not result: raise ValueError("Pinned preview panel is empty")
    if requested is not None and (not pin.exists() or json.loads(pin.read_text()).get("step")!=requested):
        atomic_json(pin,data)
        print(f"Pinned all preview excerpts from step {requested}; training sampler unchanged",flush=True)
    return result


def contextual_preview(ae,cache,rows,audio,meta):
    """Reconstruct the excerpt with its actual neighboring PCM context.
    Avoid manufacturing zero-padding boundaries at the edges of every
    reference; use identical offsets and lengths for comparison.
    """
    if not isinstance(ae,HQCodec) or "file" not in meta:
        return decode_blocks(ae,encode_blocks(ae,audio))
    row=next((r for r in rows if r["file"]==meta["file"] and r["source"]==meta["source"]),None)
    if row is None:raise ValueError("Preview source is not in held-out cache")
    pcm=np.load(Path(cache)/row["file"],mmap_mode="r")
    offset=meta["offset_samples"]-row["offset_samples"]
    length=audio.shape[-1]
    if offset<0 or offset+length>pcm.shape[-1]:raise ValueError("Preview interval exceeds PCM")
    # Preserve the original excerpt's latent-grid phase; use whole-hop
    # context on either side and never cross source/chunk boundaries.
    margin=ae.valid_margin
    left=min(margin,offset//HOP*HOP)
    right=min(margin,(pcm.shape[-1]-offset-length)//HOP*HOP)
    x=np.array(pcm[:,offset-left:offset+length+right],dtype=np.float32)
    if not np.array_equal(x[:,left:left+length],audio):raise ValueError("Preview source changed")
    y=decode_blocks(ae,encode_blocks(ae,x))
    return y[left:left+length]


def preview_panel(a,ae,va,out,step,monitor,n):
    panel=[]
    refs=[];recs=[]
    gap=np.zeros((round(SR*.25),2),dtype=np.float32)
    cursor=0
    selected=pinned_panel(a,va,out)
    if selected is None: selected=panel_selection(a,va,step,n)
    for i,(kind,seconds,audio,meta) in enumerate(selected):
        label=f"clip-{i+1:02d}"
        if kind=="fixed":
            identity=hashlib.sha256(json.dumps([meta.get("file"),meta.get("offset_samples"),audio.shape[-1],seconds]).encode()).hexdigest()[:16]
            folder=out/"fixed"/identity/label
        else:
            folder=out/(f"anchors-{audio.shape[-1]}-{a.seed}" if kind=="anchors" else f"rotating/step-{step}")/label
        ref=folder/"reference.wav";rec=folder/f"step-{step}.wav"
        y=contextual_preview(ae,getattr(a,"cache",None),va,audio,meta)
        # Decode whole latent frames but present precisely the requested length.
        length=min(audio.shape[-1],round(seconds*SR))
        audio=audio[:,:length];y=y[:length]
        if not ref.exists(): write_audio(ref,audio.T)
        write_audio(rec,y)
        if refs:
            refs.append(gap);recs.append(gap);cursor+=len(gap)
        start_sample=cursor
        refs.append(audio.T);recs.append(y);cursor+=length
        q=audio_metrics(audio.T,y,SR)
        detail=diagnose_pair(audio.T,y,SR,HOP)
        item=dict(meta,kind=kind,clip=label,requested_seconds=seconds,seconds=length/SR,combined_start_seconds=start_sample/SR,combined_end_seconds=cursor/SR,reference=str(ref.relative_to(out)),reconstruction=str(rec.relative_to(out)),diagnostics=detail,**q)
        panel.append(item)
    for kind,prefix in (("anchors","diverse_validation"),("rotating","rotating_validation"),("fixed","fixed_panel_validation")):
        group=[q for q in panel if q["kind"]==kind]
        if not group: continue
        for key in ("snr_db","ild_error_db","spectral_log_error_db","stereo_correlation_error","local_ild_error_db","local_rms_error_db","local_correlation_error"):
            monitor.scalars(step,**{prefix+"/"+key:float(np.mean([q[key] for q in group]))})
        for key in ("envelope_correlation","coherence_error","fine_structure_correlation","excess_grid_modulation_db"):
            monitor.scalars(step,**{prefix+"/"+key:float(np.mean([q["diagnostics"]["summary"][key] for q in group]))})
    if panel:
        # HQ probes need enough actual signal to exclude receptive-field
        # boundaries. Use one longer excerpt rather than the shortest anchor.
        if getattr(a,"audit_previews",True):
            hq=isinstance(ae,HQCodec)
            clip=(max(refs,key=len) if hq else refs[0]).T
            count=min(clip.shape[-1]//HOP,frames(6. if hq else 1.3)) * HOP
            if count>=HOP*4 and (not hq or count>=2*ae.valid_margin+SR//4):
                probe=torch.as_tensor(np.array(clip[:,:count],copy=True),device=next(ae.parameters()).device)[None]
                evidence=quick_probe(ae,probe)
                atomic_json(out/"audit-latest.json",dict(step=step,sample_rate=SR,hop=HOP,probe=evidence))
                monitor.scalars(step,**{"audit/"+k:v for k,v in evidence.items() if isinstance(v,(float,int))})
        reference=np.concatenate(refs,axis=0)
        reconstruction=np.concatenate(recs,axis=0)
        old=out/"reference.wav"
        if old.exists() and sf.info(old).frames!=len(reference):
            archive=out/"pre-combined-reference.wav"
            if not archive.exists(): shutil.copyfile(old,archive)
        paired_ref=out/f"step-{step}.reference.wav"
        paired_rec=out/f"step-{step}.wav"
        write_audio(paired_ref,reference)
        write_audio(paired_rec,reconstruction)
        write_audio(old,reference)
        # One common gain for both playback tracks prevents clipping while
        # retaining relative loudness. Float WAVs on disk stay unmodified.
        gain=monitor.audio_pair("audio/reference",reference,"audio/reconstruction",reconstruction,SR,step)
        if gain is None:gain=1/max(1.,float(np.abs(reference).max()),float(np.abs(reconstruction).max()))
        monitor.scalars(step,**{"validation/playback_gain":gain})
        payload=dict(step=step,sample_rate=SR,hop=HOP,clips=panel,
                     combined_reference=paired_ref.name,combined_reconstruction=paired_rec.name,
                     combined_seconds=len(reference)/SR,gap_seconds=.25,playback_gain=gain)
        atomic_json(out/"panels"/f"step-{step}.json",payload)
        atomic_json(out/"preview-latest.json",payload)


def scheduled_lr(schedule,step):
    """Step is the number of completed updates, not elapsed wall time."""
    k=max(0,step-schedule["start"])
    base=schedule["base"]
    warm=schedule["warmup"]
    decay=schedule["decay"]
    floor=schedule["floor"]
    if k<warm:return base*(.1+.9*(k+1)/warm)
    if decay==0:return base
    t=min(1.,max(0.,(k-warm)/decay))
    return base*(floor+(1-floor)*.5*(1+math.cos(math.pi*t)))


def codec_schedule(a,ae,step,restored,old=None):
    hq=isinstance(ae,HQCodec)
    requested=any(v is not None for v in (a.lr,a.lr_warmup_steps,a.lr_decay_steps,a.lr_floor_ratio))
    if old is not None and not requested:return old
    if old is not None and a.lr is not None and a.lr==old["base"] and all(v is None for v in (a.lr_warmup_steps,a.lr_decay_steps,a.lr_floor_ratio)):
        return old
    # Fresh HQ training warms up then holds a constant rate. Decay is a
    # deliberate experimental choice, never a function of the time budget.
    # An explicit rate change on continuation is a new constant-rate segment
    # unless the user explicitly asks for warmup or cosine decay.
    base=restored if a.lr is None else a.lr
    warm=a.lr_warmup_steps if a.lr_warmup_steps is not None else (500 if hq and step==0 else 0)
    decay=a.lr_decay_steps if a.lr_decay_steps is not None else 0
    floor=a.lr_floor_ratio if a.lr_floor_ratio is not None else (old["floor"] if old else .1)
    return dict(base=base,warmup=warm,decay=decay,floor=floor,start=step)


def training_active(a,step,start,stop):
    return not stop[0] and (a.steps is None or step<a.steps) and (a.minutes is None or time.monotonic()-start<a.minutes*60)


def retain_checkpoint(source,target):
    """Preserve an immutable inode of the atomically replaced checkpoint.
    Hard links avoid rewriting gigabytes; fallback to an atomic copy."""
    source,target=Path(source),Path(target)
    tmp=target.with_suffix(target.suffix+".tmp")
    if tmp.exists():tmp.unlink()
    try:os.link(source,tmp)
    except OSError:shutil.copyfile(source,tmp)
    tmp.replace(target)


@torch.no_grad()
def hq_validation_cohort(ae,lossfn,spatialfn,clips,weight):
    """Independent source-balanced, fixed validation cohort. Evaluate clips
    separately to avoid memory pressure and preserve per-recording evidence."""
    ae.eval()
    result=[]
    for audio,meta in clips:
        x=torch.from_numpy(audio[None]).to(next(ae.parameters()).device)
        y=ae.decode(ae.encode(x),noise=not getattr(ae,"structure_only",False))
        recon=float(lossfn(x,y))
        sp,terms=spatialfn(lossfn.crop(x),lossfn.crop(y))
        result.append(dict(reconstruction=recon,spatial=float(sp),objective=recon+weight*float(sp),
            envelope=float(terms["envelope"]),ild=float(terms["ild"]),complex_spatial=float(terms["complex_spatial"])))
    if not result:raise ValueError("Empty HQ validation cohort")
    return dict(clips=result,mean={k:float(np.mean([v[k] for v in result])) for k in result[0]})


def stochastic_ramp(step,warmup):
    """Completed update count; no dependence on wall time or bootstrap age."""
    return min(1.,max(0.,step/warmup)) if warmup else 1.


def train_codec(a):
    from training_report import auto_publish
    check_checkpoint(a)
    start=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    m,fingerprint=manifest(a.cache,"pcm-v1")
    resume_ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True) if a.resume else None
    capacity_path=getattr(a,"init_capacity",None)
    capacity_ck=None
    capacity_hash=None
    if capacity_path:
        if a.resume or a.init_from or not a.structure_only:
            raise ValueError("--init-capacity is a new structure-only corpus run, not resume or --init-from")
        if Path(capacity_path).resolve()==Path(a.checkpoint).resolve():
            raise ValueError("Use a separate output checkpoint")
        capacity_hash=file_hash(capacity_path)
        capacity_ck=torch.load(capacity_path,map_location="cpu",weights_only=True)
        if file_hash(capacity_path)!=capacity_hash or not capacity_ck.get("reports") or capacity_ck.get("step",0)<1:
            raise ValueError("Expected stable trained capacity state")
        cap_settings=capacity_ck["settings"]
        if cap_settings["cache"]!=fingerprint or cap_settings["seed"]!=a.seed:
            raise ValueError("Use original capacity PCM cache and seed for the controlled corpus fork")
        if a.seconds is None:a.seconds=cap_settings["seconds"]
        if a.seconds!=cap_settings["seconds"]:
            raise ValueError("Use the original capacity crop duration for this diagnostic fork")
        a.architecture=cap_settings["config"]["architecture"]
    if resume_ck is not None or a.init_from:
        source_config=resume_ck["config"] if resume_ck is not None else torch.load(a.init_from,map_location="cpu",weights_only=True)["config"]
        if source_config.get("architecture")=="hq":
            for attr,default in (("width",48),("dim",64),("depth",3),("upsample","resize"),
                                 ("loss_profile","legacy"),("signal_path","legacy"),("latent_rate_multiplier",1),("transient_dim",0),("transient_stride",64)):
                if getattr(a,attr,None) is None:setattr(a,attr,source_config.get(attr,default))
            if source_config.get("fidelity"):a.fidelity=True
    config=capacity_ck["settings"]["config"] if capacity_ck is not None else codec_config(a,m["sample_rate"])
    ae=build_codec(config).to(a.device)
    geometry(ae.sr,ae.hop,ae.dim)
    n=frames(a.seconds if a.seconds is not None else (4. if isinstance(ae,HQCodec) else 1.3))*HOP
    if isinstance(ae,HQCodec) and n<2*ae.valid_margin+SR//4:
        raise ValueError(f"HQ crop too short for valid-signal training; use --seconds >= {(2*ae.valid_margin+SR//4)/SR:.2f}")
    tr,va=split_entries(m["entries"],n,a.seed)
    holdout=sorted({r["source"] for r in va})
    if capacity_ck is not None:
        fitted={r["source"] for r in capacity_ck["reports"][0]["clips"]}
        if fitted.intersection(holdout):
            raise ValueError("Capacity fitted sources overlap corpus validation")
    degradation_hash=None
    if a.degraded:
        dm,degradation_hash=manifest(a.degraded,"degradation-v1")
        if dm["source_cache"]!=fingerprint: raise ValueError("Degraded cache does not match PCM cache")
    train_set=Windows(a.cache,tr,n,a.seed+1)
    val_set=Windows(a.cache,va,n,a.seed+2)
    hq=isinstance(ae,HQCodec)
    if a.structure_only and not hq:raise ValueError("--structure-only requires HQ")
    if hq:ae.structure_only=a.structure_only
    cohort=choose_clips(a.cache,va,n,len(holdout)*2,a.seed+991) if hq else []
    best_path=Path(a.checkpoint).with_name(Path(a.checkpoint).stem+".best.pt")
    best_info=best_path.with_suffix(".json")
    best_score=float("inf")
    if a.resume and best_info.exists() and best_path.exists():
        saved=json.loads(best_info.read_text())
        if saved.get("cache")==fingerprint and saved.get("config")==config and saved.get("crop")==n and saved.get("seed")==a.seed and saved.get("spatial_weight")==a.spatial_weight:
            best_score=float(saved["objective"])
    # Preserve the original validation curve for resumed runs; add a separate
    # diverse, long-clip monitor instead of silently changing its definition.
    fixed=val_set.batch(min(a.batch,4)).transpose(1,2).contiguous().to(a.device)
    lossfn=build_loss(ae)
    spatialfn=SpatialLoss(SR).to(a.device)
    if a.phase_weight is None:a.phase_weight=float(resume_ck.get("phase_weight",0.)) if resume_ck is not None else 0.
    if not math.isfinite(a.phase_weight) or a.phase_weight<0 or (a.phase_weight and not a.structure_only):
        raise ValueError("Phase-sensitive probe requires nonnegative weight and structure-only codec")
    if resume_ck is not None and a.phase_weight!=resume_ck.get("phase_weight",0.):
        raise ValueError("Use --init-from to change phase weight")
    from grid_loss import excess_grid_loss
    if a.grid_weight is None:a.grid_weight=float(resume_ck.get("grid_weight",0.)) if resume_ck is not None else 0.
    if not math.isfinite(a.grid_weight) or a.grid_weight<0 or (a.grid_weight and (not hq or not a.structure_only or not ae.transient_dim)):
        raise ValueError("Grid loss requires deterministic dual-rate HQ codec and nonnegative weight")
    if resume_ck is not None and a.grid_weight!=resume_ck.get("grid_weight",0.):
        raise ValueError("Use --init-from to change grid weight")
    grid_periods=sorted(set([16,ae.transient_stride,ae.hop]+[16*math.prod(ae.ratios[:k]) for k in range(1,len(ae.ratios)+1)])) if a.grid_weight else []
    if a.beta is None: a.beta=.005 if isinstance(ae,HQCodec) else 1e-4
    warmup=(20000 if ae.fidelity else 10000) if isinstance(ae,HQCodec) else 1000
    opt=torch.optim.AdamW(ae.parameters(),lr=a.lr if a.lr is not None else (1e-4 if isinstance(ae,HQCodec) else 3e-4))
    step=0
    old_schedule=None
    parent_hash=None
    init_step=0
    bootstrap_parent=False
    stochastic_warmup=0
    beta_origin=0
    if capacity_ck is not None:
        ae.load_state_dict(capacity_ck["model"])
        parent_hash=capacity_hash
        init_step=capacity_ck["step"]
        print(f"Forked capacity weights at step {init_step}; fresh optimizer and random corpus windows, held-out sources unchanged",flush=True)
        del capacity_ck
    if a.init_from:
        if Path(a.init_from).resolve()==Path(a.checkpoint).resolve(): raise ValueError("Use a new output checkpoint for --init-from")
        parent_hash=file_hash(a.init_from)
        ck=torch.load(a.init_from,map_location="cpu",weights_only=True)
        if file_hash(a.init_from)!=parent_hash: raise ValueError("Source checkpoint changed; use a stable copy")
        if ck.get("kind")!="rave-offline-v1" or ck["step"]<1 or ck["config"]!=config or ck["cache"]!=fingerprint or ck["holdout"]!=holdout:
            raise ValueError("--init-from requires matching codec geometry, PCM cache and held-out split")
        ae.load_state_dict(ck["model"])
        init_step=ck.get("init_step",0)+ck["step"]
        bootstrap_parent=bool(ck.get("structure_only",False)) and not a.structure_only
        print(f"Forked weights from {a.init_from} at step {init_step}; new optimizer and run",flush=True)
        del ck
    if a.resume:
        ck=resume_ck
        if ck.get("stage")=="refinement": raise ValueError("Use refine-codec --resume for a refinement checkpoint")
        if (ck["config"],ck["cache"],ck["seed"],ck["crop"],ck["batch"],ck["beta"],ck.get("degradation_hash"),ck.get("degrade_prob",.35))!=(config,fingerprint,a.seed,n,a.batch,a.beta,degradation_hash,a.degrade_prob):
            raise ValueError("Resume requires identical model/cache/crop/batch/seed/beta")
        if ck.get("structure_only",False)!=a.structure_only:raise ValueError("Use --init-from to change structure-only stage")
        if ck.get("spatial_weight",0.)!=a.spatial_weight: raise ValueError("Use same --spatial-weight to resume; fork with --init-from to change objective")
        parent_hash=ck.get("parent_hash");init_step=ck.get("init_step",0)
        ae.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);step=ck["step"]
        old_schedule=ck.get("lr_schedule")
        stochastic_warmup=int(ck.get("stochastic_warmup",0))
        beta_origin=int(ck.get("beta_origin",init_step))
        if a.stochastic_warmup_steps is not None and a.stochastic_warmup_steps!=stochastic_warmup:
            raise ValueError("Resume requires saved stochastic warmup; use a new fork to change it")
        train_set.rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda") and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
        del ck,resume_ck
    if not a.resume:
        stochastic_warmup=a.stochastic_warmup_steps if a.stochastic_warmup_steps is not None else (10000 if bootstrap_parent or (hq and ae.fidelity and not a.structure_only and not a.init_from) else 0)
        beta_origin=0 if bootstrap_parent else init_step
    if stochastic_warmup and (not hq or a.structure_only):raise ValueError("Stochastic warmup requires non-bootstrap HQ training")
    if hq:ae.stochastic_scale=stochastic_ramp(step,stochastic_warmup)
    if bootstrap_parent or stochastic_warmup:print(f"Stochastic transition: {stochastic_warmup} ramp updates; KL warmup uses stage-local count",flush=True)
    schedule=codec_schedule(a,ae,step,opt.param_groups[0]["lr"],old_schedule)
    for group in opt.param_groups:group["lr"]=scheduled_lr(schedule,step)
    print(f"LR schedule: {schedule}",flush=True)
    if isinstance(ae,HQCodec): print(f"HQ valid center: {(n-2*ae.valid_margin)/SR:.3f}s; context per side: {ae.valid_margin/SR:.3f}s; beta={a.beta:g}",flush=True)
    print(f"Effective learning rate: {opt.param_groups[0]['lr']:.6g}",flush=True)
    def checkpoint():
        save_checkpoint(a.checkpoint,dict(kind="rave-offline-v1",config=config,cache=fingerprint,seed=a.seed,
            crop=n,batch=a.batch,beta=a.beta,structure_only=a.structure_only,stochastic_warmup=stochastic_warmup,stochastic_scale=stochastic_ramp(step,stochastic_warmup),beta_origin=beta_origin,lr_schedule=schedule,spatial_weight=a.spatial_weight,phase_weight=a.phase_weight,grid_weight=a.grid_weight,parent_hash=parent_hash,init_step=init_step,degradation_hash=degradation_hash,degrade_prob=a.degrade_prob,holdout=holdout,step=step,model=ae.state_dict(),optimizer=opt.state_dict(),rng=train_set.rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    print(f"Codec: {config}; hop={HOP}; crop={n/SR:.3f}s; parameters={sum(p.numel() for p in ae.parameters()):,}; files={len({r['source'] for r in tr})}/{len({r['source'] for r in va})}",flush=True)
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    if a.device.startswith("cuda"): torch.cuda.reset_peak_memory_stats(a.device)
    out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
    last_save=time.monotonic()
    initial_step=step
    progress=Progress(step,a.steps,start,a.minutes,a.progress_every)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard,a.logdir)
    monitor.text("run/config",json.dumps(vars(a),default=str,indent=2),step)
    stop,previous=stop_handler()
    validation_seconds=0.
    while training_active(a,step,start,stop):
        ae.train()
        x,inp=train_set.paired_batch(a.batch,a.degraded,a.degrade_prob)
        x=x.transpose(1,2).contiguous().to(a.device)
        inp=inp.transpose(1,2).contiguous().to(a.device)
        if isinstance(ae,HQCodec): x,inp=augment_stereo(x,inp)
        for group in opt.param_groups:group["lr"]=scheduled_lr(schedule,step)
        opt.zero_grad(set_to_none=True)
        if hq:ae.stochastic_scale=stochastic_ramp(step+1,stochastic_warmup)
        with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
            if a.grid_weight:y,kl,slow_output=ae(inp,structure_only=True,return_slow=True)
            else:y,kl=ae(inp,structure_only=a.structure_only) if hq else ae(inp)
        recon=lossfn(x,y)
        spatial_x,spatial_y=(lossfn.crop(x),lossfn.crop(y)) if isinstance(ae,HQCodec) else (x,y)
        spatial,spatial_terms=spatialfn(spatial_x,spatial_y) if a.spatial_weight else (recon.new_zeros(()),{})
        loss=recon+a.spatial_weight*spatial+(0. if a.structure_only else a.beta*min(1,(step+beta_origin+1)/warmup))*kl
        if a.phase_weight:
            # Signed sample and signed slope errors, normalized against
            # per-recording energy (shared across ears). Retain all original
            # spectral/transient supervision; no signal filtering.
            target=spatial_x.float(); pred=spatial_y.float()
            def relative_mse(u,v):
                power=u.square().mean((1,2)).detach().clamp_min(1e-8)
                return ((u-v).square().mean((1,2))/power).mean()
            phase=.5*(relative_mse(target,pred)+relative_mse(target.diff(dim=-1),pred.diff(dim=-1)))
            loss=loss+a.phase_weight*phase
        else:phase=recon.new_zeros(())
        if a.grid_weight:
            grid_slow=excess_grid_loss(spatial_x,lossfn.crop(slow_output),grid_periods)
            grid_full=excess_grid_loss(spatial_x,spatial_y,grid_periods)
            loss=loss+a.grid_weight*.5*(grid_slow+grid_full)
        else:grid_slow=grid_full=recon.new_zeros(())
        if not torch.isfinite(loss): raise RuntimeError("Nonfinite loss")
        loss.backward()
        grad=nn.utils.clip_grad_norm_(ae.parameters(),5,error_if_nonfinite=True)
        opt.step();step+=1
        eta=progress.report(step,a.every,last_save,preview_interval=a.validation_minutes*60)
        if step==initial_step+1 or step%a.log_every==0 or eta is not None:
            monitor.scalars(step,**{"train/loss":loss.item(),"train/recon":recon.item(),"train/kl":kl.item(),"train/lr":opt.param_groups[0]["lr"],"train/phase_error":phase.item(),"train/phase_weight":a.phase_weight,"train/grid_slow":grid_slow.item(),"train/grid_full":grid_full.item(),"train/grid_weight":a.grid_weight})
            if a.spatial_weight: monitor.scalars(step,**{"spatial/train_"+k:v.item() for k,v in spatial_terms.items()})
            monitor.scalars(step,**{"train/gradient_norm":grad.item(),"train/beta_effective":0. if a.structure_only else a.beta*min(1,(step+beta_origin)/warmup)})
            if hq:
                # Relative signal and gradient scales reveal early encoder collapse.
                def gradnorm(params):
                    return float(torch.stack([p.grad.detach().float().norm().square() for p in params if p.grad is not None]).sum().sqrt())
                monitor.scalars(step,**{"train/encoder_grad_norm":gradnorm(ae.encoder.parameters()),"train/decoder_grad_norm":gradnorm(ae.decoder.parameters()),"train/structure_only":float(a.structure_only),"train/stochastic_scale":ae.stochastic_scale})
            if isinstance(ae,HQCodec): monitor.scalars(step,**{"train/hq_"+k:v.item() for k,v in lossfn.last.items()})
        if eta is not None:
            print(f"recon={recon.item():.4f} kl={kl.item():.4f} total={loss.item():.4f}",flush=True)
            monitor.scalars(step,**{"performance/"+k:v for k,v in eta.items() if k!="step"})
        if step==initial_step+1 or step%a.every==0 or time.monotonic()-last_save>=a.validation_minutes*60 or not training_active(a,step,start,stop):
            # Persist the optimizer and RNG before any potentially expensive
            # validation/preview. A preview failure must not discard training.
            checkpoint()
            validation_start=time.monotonic()
            ae.eval()
            with torch.no_grad():
                mu,logvar=ae.distribution(fixed)
                y=ae.decode(mu,noise=not a.structure_only) if hq else ae.decode(mu)
                val=lossfn(fixed,y).item()
                posterior_std=float(torch.exp(.5*logvar).mean())
                latent_std=float(mu.std(dim=-1,unbiased=False).mean())
                vsp,vterms=spatialfn(lossfn.crop(fixed),lossfn.crop(y)) if isinstance(ae,HQCodec) else spatialfn(fixed,y)
            elapsed=time.monotonic()-start
            mem=torch.cuda.max_memory_allocated(a.device)/2**30 if a.device.startswith("cuda") else 0
            print(f"step={step} recon={recon.item():.4f} kl={kl.item():.4f} val={val:.4f} steps/s={(step-initial_step)/max(elapsed,.001):.2f} peakVRAM={mem:.2f}GiB",flush=True)
            print(f"spatial validation: envelope={vterms['envelope'].item():.4f} ILD={vterms['ild'].item():.4f} relative phase/coherence={vterms['complex_spatial'].item():.4f}",flush=True)
            monitor.scalars(step,**{"spatial/validation_"+k:v.item() for k,v in vterms.items()})
            monitor.scalars(step,**{"validation/posterior_std":posterior_std,"validation/latent_temporal_std":latent_std})
            cohort_report=hq_validation_cohort(ae,lossfn,spatialfn,cohort,a.spatial_weight) if hq else None
            if cohort_report is not None:
                avg=cohort_report["mean"]
                atomic_json(out/"cohort-latest.json",dict(step=step,sample_rate=SR,**cohort_report))
                monitor.scalars(step,**{"validation/cohort_"+k:v for k,v in avg.items()})
                print(f"Held-out cohort ({len(cohort)} clips): objective={avg['objective']:.5f}",flush=True)
                if stochastic_ramp(step,stochastic_warmup)>=1. and avg["objective"]<best_score:
                    best_score=avg["objective"]
                    retain_checkpoint(a.checkpoint,best_path)
                    atomic_json(best_info,dict(step=step,objective=best_score,cache=fingerprint,config=config,crop=n,seed=a.seed,spatial_weight=a.spatial_weight))
                    print(f"Saved best held-out checkpoint {best_path}",flush=True)
            if a.keep_every and step%a.keep_every==0:
                retain_checkpoint(a.checkpoint,Path(a.checkpoint).with_name(Path(a.checkpoint).stem+f".step-{step}.pt"))
            append_log(a.checkpoint,dict(step=step,lr=opt.param_groups[0]["lr"],spatial_val=vsp.item(),recon=recon.item(),kl=kl.item(),val=val,elapsed_seconds=elapsed,steps_per_second=(step-initial_step)/max(elapsed,.001),peak_vram_gib=mem))
            ref=fixed[0].T.cpu().numpy(); rec=y[0].T.cpu().numpy()
            monitor.scalars(step,**{"validation/loss":val,"performance/peak_vram_gib":mem,"validation/reconstruction_peak":float(np.abs(rec).max())})
            preview_panel(a,ae,va,out,step,monitor,n)
            last_save=time.monotonic()
            overhead=last_save-validation_start;validation_seconds+=overhead
            monitor.scalars(step,**{"performance/validation_seconds":overhead,"performance/validation_fraction":validation_seconds/max(last_save-start,1e-6),"performance/training_crops_per_second":a.batch*(step-initial_step)/max(last_save-start-validation_seconds,1e-6)})
            print(f"Validation and preview took {overhead:.2f}s; cumulative overhead {100*validation_seconds/max(last_save-start,1e-6):.1f}%",flush=True)
            auto_publish()
    checkpoint()
    monitor.close()
    auto_publish(force=True)
    signal.signal(signal.SIGINT,previous)
    print(f"Saved {a.checkpoint} at step {step}",flush=True)


def compare_codec_lr(a):
    """Paired short experiments from the same optimizer, model and RNG state."""
    if len(set(a.rates))!=len(a.rates): raise ValueError("Use distinct rates")
    source_hash=file_hash(a.codec)
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    if file_hash(a.codec)!=source_hash: raise ValueError("Checkpoint changed while loading")
    if ck.get("kind")!="rave-offline-v1" or ck.get("stage")=="refinement" or ck["step"]<1:
        raise ValueError("Expected a trained base codec with AdamW state")
    if ck.get("structure_only"):raise ValueError("LR sweep does not yet support deterministic bootstrap")
    if ck.get("degradation_hash") is not None:
        raise ValueError("Learning-rate experiment currently supports clean-input training checkpoints only")
    m,fingerprint=manifest(a.cache,"pcm-v1")
    if fingerprint!=ck["cache"]: raise ValueError("Use original PCM cache")
    n,batch=ck["crop"],ck["batch"]
    tr,va=split_entries(m["entries"],n,ck["seed"],set(ck["holdout"]))
    sr=ck["config"]["sr"]
    holdout=choose_clips(a.cache,va,n,len({r["source"] for r in va})*a.per_source,a.seed)
    if not holdout: raise ValueError("Empty holdout")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    torch.set_float32_matmul_precision("high")
    spatialfn=SpatialLoss(sr).to(a.device)
    weight=ck.get("spatial_weight",0.)
    beta=ck["beta"]
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    fixed=[torch.from_numpy(audio[None]).to(a.device) for audio,_ in holdout]
    def validate(model):
        model.eval()
        results=[]
        with torch.no_grad():
            for x in fixed:
                mu,logvar=model.distribution(x)
                y=model.decode(mu)
                recon=lossfn(x,y)
                sp,terms=spatialfn(lossfn.crop(x),lossfn.crop(y)) if isinstance(model,HQCodec) else spatialfn(x,y)
                kl=.5*(mu.square()+logvar.exp()-logvar-1).mean()
                xx=x[0].T.cpu().numpy();yy=y[0].T.cpu().numpy()
                q=audio_metrics(xx,yy,sr)
                results.append(dict(recon=recon.item(),spatial=sp.item(),objective=(recon+weight*sp+beta*kl).item(),
                                    envelope=terms["envelope"].item(),ild=terms["ild"].item(),
                                    complex_spatial=terms["complex_spatial"].item(),**{k:q[k] for k in
                                    ("snr_db","local_ild_error_db","local_rms_error_db","spectral_log_error_db","local_correlation_error")}))
        mean={k:float(np.mean([v[k] for v in results])) for k in results[0]}
        return dict(mean=mean,per_clip=results)
    initial=None;results={}
    for rate in a.rates:
        # load_state_dict can alias CPU tensors; deep-copy optimizer state for
        # each branch so candidates cannot contaminate the starting point.
        import copy
        model=build_codec(ck["config"]).to(a.device)
        lossfn=build_loss(model)
        model.load_state_dict(ck["model"])
        opt=torch.optim.AdamW(model.parameters(),lr=rate)
        opt.load_state_dict(copy.deepcopy(ck["optimizer"]))
        for group in opt.param_groups: group["lr"]=rate
        windows=Windows(a.cache,tr,n,ck["seed"]+1);windows.rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda"):
            if ck.get("cuda_rng") is not None: torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
            else: torch.cuda.manual_seed(a.seed)
        if initial is None: initial=validate(model)
        curve=[];grads=[];losses=[]
        for step in range(1,a.steps+1):
            model.train()
            x=windows.batch(batch).transpose(1,2).contiguous().to(a.device)
            if isinstance(model,HQCodec): x,_=augment_stereo(x,x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                y,kl=model(x)
            recon=lossfn(x,y);sp,_=spatialfn(lossfn.crop(x),lossfn.crop(y)) if isinstance(model,HQCodec) else spatialfn(x,y)
            loss=recon+weight*sp+beta*min(1,(ck["step"]+ck.get("init_step",0)+step)/(10000 if isinstance(model,HQCodec) else 1000))*kl
            if not torch.isfinite(loss): raise RuntimeError("Nonfinite LR candidate")
            loss.backward()
            grad=nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
            grads.append(float(grad));losses.append(float(loss.detach()))
            if step==a.steps or step%max(1,a.steps//3)==0:
                q=validate(model)
                curve.append(dict(step=step,**q["mean"]))
                print(f"LR {rate:g}: {step}/{a.steps} held-out objective={q['mean']['objective']:.5f}, spatial={q['mean']['spatial']:.5f}",flush=True)
        results[f"{rate:g}"]=dict(rate=rate,curve=curve,final=q,mean_train_loss=float(np.mean(losses)),
                                  mean_grad_norm=float(np.mean(grads)),gradient_clip_fraction=float(np.mean(np.array(grads)>5)))
        del model,opt
    # Compare per-clip paired differences, not only a single averaged number.
    report=dict(step=ck["step"],sample_rate=sr,checkpoint_hash=source_hash,updates_per_rate=a.steps,
                batch=batch,baseline=initial,candidates=results,clips={})
    atomic_json(out/"report.json",report)
    print(f"Saved {out/'report.json'}; source checkpoint unchanged",flush=True)


def refine_codec(a):
    from training_report import auto_publish
    check_checkpoint(a)
    if Path(a.codec).resolve()==Path(a.checkpoint).resolve(): raise ValueError("Refinement requires a new output checkpoint")
    start=time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    source_hash=file_hash(a.codec)
    ae=load_codec(a.codec,a.device)
    source=torch.load(a.codec,map_location="cpu",weights_only=True)
    if file_hash(a.codec)!=source_hash: raise ValueError("Source codec changed; use a stable checkpoint")
    m,fingerprint=manifest(a.cache,"pcm-v1")
    deterministic=bool(source.get("structure_only",False))
    if deterministic and not a.deterministic:raise ValueError("Use --deterministic for deliberate noise-free refinement")
    if a.deterministic and not deterministic:raise ValueError("--deterministic requires a structure-only source codec")
    if not deterministic and source.get("stochastic_scale",1.)<1.:raise ValueError("Finish stochastic ramp before refinement")
    phase_weight=float(source.get("phase_weight",0.)) if deterministic else 0.
    grid_weight=float(source.get("grid_weight",0.)) if deterministic else 0.
    if fingerprint!=source["cache"]: raise ValueError("Use the original PCM cache")
    hq=isinstance(ae,HQCodec)
    n=frames(a.seconds if a.seconds is not None else (4. if hq else 1.3))*HOP
    if hq and n<2*ae.valid_margin+SR//4:raise ValueError("HQ refinement crop too short; use --seconds 4 or more")
    tr,va=split_entries(m["entries"],n,a.seed,set(source["holdout"]))
    train_set=Windows(a.cache,tr,n,a.seed+1)
    val_set=Windows(a.cache,va,n,a.seed+2)
    fixed=val_set.batch(min(a.batch,4)).transpose(1,2).contiguous().to(a.device)
    ae.requires_grad_(False)
    progressive=source["config"].get("architecture")=="progressive"
    if progressive:
        if not deterministic or ae.transient_dim:
            raise ValueError("Progressive refinement currently supports standalone base only")
        for module in (ae.stem,ae.stages,ae.wave):module.requires_grad_(True)
        # Legacy codec audit assumes ae.decoder and a learned posterior.
        a.audit_previews=False
    else:
        ae.decoder.requires_grad_(True)
        if deterministic:
            ae.decoder.noise.requires_grad_(False)
            if ae.decoder.noise_long is not None:ae.decoder.noise_long.requires_grad_(False)
    progressive_settings=source.get("progressive_settings",{}) if progressive else {}
    latent_noise=float(progressive_settings.get("noise",0.))
    relative_noise=bool(progressive_settings.get("relative_noise",False))
    if relative_noise:phase_weight=float(progressive_settings.get("phase_weight",0.))
    fidelity=getattr(ae,"fidelity",False)
    if a.critic_width is None:a.critic_width=96 if fidelity else 16
    if a.adv_weight is None:a.adv_weight=1. if fidelity else .1
    critic=(HQCritic(a.critic_width,SR,fidelity) if hq else MultiScaleCritic(a.critic_width)).to(a.device)
    if a.fm_weight is None:a.fm_weight=20. if fidelity else (5. if hq else 1.)
    if a.discriminator_every is None:a.discriminator_every=4 if fidelity else (2 if hq else 1)
    print(f"Critics: {sum(p.numel() for p in critic.parameters()):,} parameters; D every {a.discriminator_every} steps",flush=True)
    lossfn=build_loss(ae)
    opt_g=torch.optim.AdamW([p for p in ae.parameters() if p.requires_grad],lr=a.lr,betas=(.8,.99))
    opt_d=torch.optim.AdamW(critic.parameters(),lr=a.lr,betas=(.8,.99))
    settings=dict(crop=n,batch=a.batch,seed=a.seed,critic_width=a.critic_width,lr=a.lr,
                  adv_weight=a.adv_weight,fm_weight=a.fm_weight,warmup=a.warmup)
    if hq or a.discriminator_every!=1:settings["discriminator_every"]=a.discriminator_every
    if deterministic:settings.update(deterministic=True,phase_weight=phase_weight,grid_weight=grid_weight)
    if progressive:settings["latent_noise"]=latent_noise
    if relative_noise:settings["relative_noise"]=True
    step=0
    if a.resume:
        ck=torch.load(a.checkpoint,map_location=a.device,weights_only=True)
        if ck.get("stage")!="refinement" or ck["parent_hash"]!=source_hash or ck["cache"]!=fingerprint or ck["settings"]!=settings:
            raise ValueError("Resume requires identical refinement settings, source codec and PCM cache")
        ae.load_state_dict(ck["model"]);critic.load_state_dict(ck["critic"])
        opt_g.load_state_dict(ck["optimizer_g"]);opt_d.load_state_dict(ck["optimizer_d"])
        step=ck["step"];train_set.rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda") and ck["cuda_rng"] is not None: torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
    def checkpoint():
        if deterministic:
            for key,value in ae.encoder.state_dict().items():
                if not torch.equal(value.detach().cpu(),source["model"]["encoder."+key]):raise RuntimeError("Frozen encoder changed: "+key)
        save_checkpoint(a.checkpoint,dict(kind="rave-offline-v1",stage="refinement",config=source["config"],
            cache=fingerprint,holdout=source["holdout"],parent_hash=source_hash,settings=settings,
            step=step,structure_only=deterministic,stochastic_scale=source.get("stochastic_scale",1.),phase_weight=phase_weight,grid_weight=grid_weight,model=ae.state_dict(),critic=critic.state_dict(),optimizer_g=opt_g.state_dict(),
            optimizer_d=opt_d.state_dict(),rng=train_set.rng.getstate(),torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    initial=step
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard,a.logdir)
    monitor.text("run/config",json.dumps(vars(a),default=str,indent=2),step)
    progress=Progress(step,a.steps,start,a.minutes,a.progress_every)
    out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
    last_save=time.monotonic()
    stop,previous=stop_handler()
    print(f"{'HQ' if hq else 'Experimental legacy'} refinement: {SR} Hz, frozen encoder, {a.warmup} discriminator-only warmup steps",flush=True)
    try:
        if step==0:
            ae.eval()
            preview_panel(a,ae,va,out,0,monitor,n)
        while training_active(a,step,start,stop):
            x=train_set.batch(a.batch).transpose(1,2).contiguous().to(a.device)
            # FP32 by default for this experimental adversarial phase.
            if hq:x,_=augment_stereo(x,x)
            stats=refine_update(ae,critic,x,opt_g,opt_d,lossfn,a.adv_weight,a.fm_weight,step>=a.warmup,
                                step<a.warmup or (step-a.warmup)%a.discriminator_every==0,decode_noise=False if deterministic else None,phase_weight=phase_weight,grid_weight=grid_weight,latent_noise=latent_noise,relative_noise=relative_noise)
            step+=1
            eta=progress.report(step,a.every,last_save)
            if step==initial+1 or step%a.log_every==0 or eta is not None:
                monitor.scalars(step,**{"refinement/"+k:v for k,v in stats.items()})
            if eta is not None:
                print(" ".join(f"{k}={v:.4f}" for k,v in stats.items()),flush=True)
            if step==initial+1 or step%a.every==0 or time.monotonic()-last_save>=300 or not training_active(a,step,start,stop):
                ae.eval()
                with torch.no_grad():
                    y=ae.decode(ae.encode(fixed),noise=False) if deterministic else ae.decode(ae.encode(fixed))
                    val=lossfn(fixed,y).item()
                checkpoint()
                if a.keep_every and step%a.keep_every==0:
                    retain_checkpoint(a.checkpoint,Path(a.checkpoint).with_name(Path(a.checkpoint).stem+f".step-{step}.pt"))
                append_log(a.checkpoint,dict(step=step,val=val,**stats))
                monitor.scalars(step,**{"validation/loss":val})
                print(f"refinement step={step} val={val:.4f}",flush=True)
                preview_panel(a,ae,va,out,step,monitor,n)
                last_save=time.monotonic()
                auto_publish()
        checkpoint()
    finally:
        monitor.close()
        signal.signal(signal.SIGINT,previous)
    auto_publish(force=True)
    print(f"Saved refinement checkpoint {a.checkpoint} at step {step}; compare with original codec before using",flush=True)


def prepare(a):
    codec_hash=file_hash(a.codec)
    ae=load_codec(a.codec,a.device)
    m,fingerprint=manifest(a.input,"pcm-v1")
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    if file_hash(a.codec)!=codec_hash: raise ValueError("Codec changed while loading; finish training or copy a stable checkpoint")
    diagnostic=bool(ck.get("structure_only") or ck.get("stochastic_scale",1.)<1.)
    if diagnostic and not getattr(a,"diagnostic_codec",False):raise ValueError("Train the stochastic/regularized stage before preparing generative latents, or explicitly use --diagnostic-codec for a disposable prior test")
    if ck["cache"]!=fingerprint: raise ValueError("Codec must be trained on this PCM cache to preserve held-out split")
    if m["sample_rate"]!=SR: raise ValueError("PCM rate does not match codec")
    out=Path(a.cache)
    stage=out/"partial.json"
    final=out/"manifest.json"
    settings=dict(kind="latent-v1",sample_rate=SR,hop=HOP,dim=DIM,codec_hash=codec_hash,
                  source_cache=fingerprint,holdout=ck["holdout"],min_seconds=a.min_seconds)
    if diagnostic:settings["diagnostic_codec"]=True
    # New manifests retain codec architecture; old partial caches remain resumable.
    if not a.resume or (not stage.exists() and not final.exists()):
        settings["codec_architecture"]=ck["config"].get("architecture","legacy")
    else:
        existing=json.loads((final if final.exists() else stage).read_text())
        if "codec_architecture" in existing:settings["codec_architecture"]=ck["config"].get("architecture","legacy")
    eligible=[row for row in m["entries"] if row["frames"]//HOP>=frames(a.min_seconds)]
    if not eligible: raise ValueError("No eligible latents")
    rows=[]
    if a.resume:
        if final.exists():
            done=json.loads(final.read_text())
            if any(done.get(k)!=v for k,v in settings.items()): raise ValueError("Completed cache settings differ")
            print("Latent cache already complete");return
        if not stage.exists(): raise ValueError("No partial latent cache to resume")
        partial=json.loads(stage.read_text())
        if any(partial.get(k)!=v for k,v in settings.items()): raise ValueError("Resume requires the same codec, PCM cache and settings")
        rows=partial["entries"]
        if len(rows)>len(eligible): raise ValueError("Invalid partial cache length")
        for row,expected in zip(rows,eligible):
            if row["file"]!=expected["file"] or row["frames"]!=expected["frames"]//HOP:
                raise ValueError("Partial latent cache ordering differs")
            z=np.load(out/row["file"],mmap_mode="r")
            if z.shape!=(DIM,row["frames"]) or z.dtype!=np.float16 or not np.isfinite(z).all():
                raise ValueError("Invalid partial latent file "+row["file"])
    elif out.exists() and any(out.iterdir()): raise ValueError("Use new empty latent cache or --resume")
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(stage,dict(settings,entries=rows))
    started=time.monotonic()
    progress=Progress(len(rows),len(eligible),started,interval=10)
    try:
        for row in eligible[len(rows):]:
            pcm=np.load(Path(a.input)/row["file"],mmap_mode="r")
            n=pcm.shape[-1]//HOP
            z=encode_blocks(ae,pcm)
            if np.abs(z).max()>np.finfo(np.float16).max: raise RuntimeError("Latents exceed float16 range")
            tmp=out/(row["file"]+".tmp")
            with tmp.open("wb") as f: np.save(f,z.astype(np.float16))
            tmp.replace(out/row["file"])
            rows.append(dict(row,frames=n))
            atomic_json(stage,dict(settings,entries=rows))
            progress.report(len(rows),force=len(rows)==len(eligible))
    except KeyboardInterrupt:
        print(f"Saved {len(rows)}/{len(eligible)} chunks. Resume with identical command plus --resume.",flush=True)
        return
    if file_hash(a.codec)!=codec_hash: raise RuntimeError("Codec changed during preparation; restore the exact original checkpoint before resuming")
    stage.replace(final)
    print(f"Prepared {len(rows)} latent chunks; {sum(r['frames'] for r in rows)*HOP/SR/3600:.2f} audio hours",flush=True)


def read_cache(cache):
    m,fingerprint=manifest(cache,"latent-v1")
    geometry(m["sample_rate"],m["hop"],m["dim"])
    return m,fingerprint


def split_entries(entries, n, seed, holdout=None):
    eligible = [r for r in entries if r["frames"] >= n]
    if holdout is None:
        sources=sorted({r["source"] for r in eligible})
        if len(sources)<2: raise ValueError("Need two independent recordings long enough for context")
        random.Random(seed).shuffle(sources)
        holdout=set(sources[:max(1,round(len(sources)*.15))])
    train=[r for r in eligible if r["source"] not in holdout]
    val=[r for r in eligible if r["source"] in holdout]
    if not train or not val: raise ValueError("No eligible train or held-out recordings at requested context; shorten context or expand corpus")
    return train,val


def stats(cache, rows):
    total = np.zeros(DIM, np.float64)
    squares = np.zeros(DIM, np.float64)
    count = 0
    for row in rows:
        x = np.asarray(np.load(Path(cache)/row["file"], mmap_mode="r"), dtype=np.float64)
        total += x.sum(axis=1)
        squares += (x*x).sum(axis=1)
        count += x.shape[1]
    mean = total/count
    std = np.sqrt(np.maximum(squares/count - mean**2, 1e-6))
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


class Windows:
    def __init__(self, cache, rows, n, seed):
        self.cache, self.rows, self.n = Path(cache), rows, n
        self.rng = random.Random(seed)
        self.weights = [r["frames"] - n + 1 for r in rows]
        self.maps=OrderedDict()

    def open_array(self,path):
        # Memory-map cache is bounded; resident pages remain managed by the OS.
        # All crops are copied before another map can be evicted.
        if path in self.maps:
            self.maps.move_to_end(path)
            return self.maps[path]
        arr=np.load(path,mmap_mode="r")
        self.maps[path]=arr
        if len(self.maps)>64:self.maps.popitem(last=False)
        return arr

    def batch(self, b):
        return self.paired_batch(b,None,0)[0]

    def paired_batch(self,b,degraded,prob):
        xs,ys = [],[]
        for row in self.rng.choices(self.rows, weights=self.weights, k=b):
            x = self.open_array(self.cache/row["file"])
            start = self.rng.randrange(x.shape[1]-self.n+1)
            target=np.array(x[:,start:start+self.n].T,dtype=np.float32)
            xs.append(target)
            if degraded:
                if self.rng.random()<prob:
                    corrupt=self.open_array(Path(degraded)/row["file"])
                    if corrupt.shape!=x.shape: raise ValueError("Misaligned degradation cache")
                    ys.append(np.array(corrupt[:,start:start+self.n].T,dtype=np.float32))
                else:ys.append(target)
        target=torch.from_numpy(np.stack(xs))
        return target,torch.from_numpy(np.stack(ys)) if degraded else target


def embedding(t, width):
    f = torch.exp(-math.log(10000)*torch.arange(width//2, device=t.device)/max(1,width//2-1))
    v = t.float()[..., None]*f
    return torch.cat([v.sin(), v.cos()], -1)


class Prior(nn.Module):
    def __init__(self, width=128, layers=4, dim=32, patch=4, conditional=False):
        super().__init__()
        if width % 32 or layers < 1:
            raise ValueError("Width must be a positive multiple of 32; layers >= 1")
        self.width,self.dim,self.patch = width,dim,patch
        self.conditional=conditional
        if conditional: self.mask_embedding=nn.Linear(1,width,bias=False)
        self.input = nn.Linear(dim*patch, width)
        self.time = nn.Sequential(nn.Linear(width,width), nn.SiLU(), nn.Linear(width,width))
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(
            width, 4, 4*width, dropout=0, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,dim*patch))

    def forward(self, x, t, known=None):
        b,n,d=x.shape
        if n%self.patch: raise ValueError("Prior length must align to patch size")
        x=x.reshape(b,n//self.patch,d*self.patch)
        pos = embedding(torch.arange(x.shape[1], device=x.device), self.width)
        h = self.input(x) + pos[None] + self.time(embedding(t*1000,self.width))[:,None]
        if self.conditional:
            mask=torch.zeros((b,n),device=x.device) if known is None else known.float()
            h=h+self.mask_embedding(mask.reshape(b,n//self.patch,self.patch).mean(-1,keepdim=True))
        elif known is not None: raise ValueError("Checkpoint does not support prefix conditioning")
        return self.output(self.blocks(h)).reshape(b,n,d)


def build_prior(config):
    return FlowTransformer(**config) if config.get("architecture")=="dit" else Prior(**config)


def prior_config(arch,width,layers,dim,patch,conditional):
    q=dict(width=width or (256 if arch=="dit" else 128),layers=layers or (8 if arch=="dit" else 4),dim=dim,patch=patch,conditional=conditional)
    if arch=="dit":q["architecture"]="dit"
    return q


def flow_loss(model, x, generator=None, time_distribution="uniform"):
    t = flow_times(x.shape[0],x.device,generator,time_distribution)
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    mix = x*(1-t[:,None,None]) + noise*t[:,None,None]
    if not model.conditional:
        return (model(mix,t).float()-(noise-x)).square().mean()
    # Half unconditional, half clean-prefix conditional. Only unknown frames
    # contribute to velocity loss. Prefix lengths align with model patches.
    b,n,d=x.shape
    patches=n//model.patch
    lo=max(1,patches//4); hi=max(lo+1,3*patches//4+1)
    prefix=torch.randint(lo,hi,(b,),device=x.device,generator=generator)*model.patch
    prefix=prefix.clamp(max=n-model.patch)
    prefix=prefix*(torch.rand(b,device=x.device,generator=generator)<.5)
    known=torch.arange(n,device=x.device)[None,:]<prefix[:,None]
    mix=torch.where(known[...,None],x,mix)
    error=(model(mix,t,known).float()-(noise-x)).square()
    return (error*(~known[...,None])).sum()/((~known).sum()*d).clamp_min(1)


def save_checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def prior_architecture(a,m):
    if a.prior_arch:return a.prior_arch
    architecture=m.get("codec_architecture")
    if a.codec:
        if file_hash(a.codec)!=m["codec_hash"]:raise ValueError("Codec does not match cached latents")
        ck=torch.load(a.codec,map_location="cpu",weights_only=True)
        architecture=ck["config"].get("architecture","legacy")
    if architecture is None:
        print("Legacy cache has no codec architecture metadata; defaulting to legacy. Pass --prior-arch dit or the exact --codec for HQ.",flush=True)
    return "dit" if architecture in ("hq","progressive") else "legacy"


def history_cohort(cache,rows,n,seed,per_source=1):
    """Equal number of fixed windows per eligible held-out recording."""
    sources=sorted({row["source"] for row in rows})
    samples=[]
    for i,source in enumerate(sources):
        sampler=Windows(cache,[row for row in rows if row["source"]==source],n,seed+i)
        samples.append(sampler.batch(per_source))
    return torch.cat(samples),[source for source in sources for _ in range(per_source)]


def train(a):
    from training_report import auto_publish
    check_checkpoint(a)
    start = time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(a.device)
    m, fingerprint = read_cache(a.cache)
    if m.get("diagnostic_codec") and not getattr(a,"diagnostic_codec",False):raise ValueError("Diagnostic cache requires --diagnostic-codec; not a production prior")
    rows=m["entries"]
    n = math.ceil(frames(a.seconds)/a.patch)*a.patch
    tr, va = split_entries(rows,n,a.seed,set(m["holdout"]))
    mean,std = stats(a.cache,tr)
    mean,std = mean.to(a.device),std.to(a.device)
    if a.resume:
        old=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
        arch=a.prior_arch or old["config"].get("architecture","legacy")
        config=prior_config(arch,a.width or old["config"]["width"],a.layers or old["config"]["layers"],DIM,a.patch,old["config"].get("conditional",False))
        if "conditional" not in old["config"]: config.pop("conditional")
        del old
    else:
        arch=prior_architecture(a,m)
        config=prior_config(arch,a.width,a.layers,DIM,a.patch,not a.unconditional)
    model=build_prior(config).to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr)
    train_set = Windows(a.cache,tr,n,a.seed+1)
    val_set = Windows(a.cache,va,n,a.seed+2)
    fixed = (val_set.batch(max(4,min(16,a.batch))).to(a.device)-mean)/std
    history_fixed,_=history_cohort(a.cache,va,n,a.seed+211)
    history_fixed=(history_fixed.to(a.device)-mean)/std
    step = 0
    ck=None
    if a.resume:
        ck = torch.load(a.checkpoint,map_location=a.device,weights_only=True)
        if (ck["config"],ck["frames"],ck["cache"],ck["seed"],ck["batch"]) != (config,n,fingerprint,a.seed,a.batch):
            raise ValueError("Resume requires identical model, context, cache, seed and batch")
        if ck.get("time_distribution","uniform")!=a.time_distribution: raise ValueError("Resume requires same --time-distribution")
        if ck.get("ema_decay",a.ema_decay)!=a.ema_decay: raise ValueError("Resume requires same --ema-decay")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        train_set.rng.setstate(ck["window_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda") and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
    ema=EMA(model,a.ema_decay)
    if ck is not None and "ema" in ck: ema.load_state_dict(ck["ema"])
    del ck
    def checkpoint():
        save_checkpoint(a.checkpoint, dict(config=config,frames=n,cache=fingerprint,
            mean=mean.cpu(),std=std.cpu(),model=model.state_dict(),optimizer=opt.state_dict(),
            ema=ema.state_dict(),ema_decay=a.ema_decay,time_distribution=a.time_distribution,
            sample_rate=SR,hop=HOP,dim=DIM,codec_hash=m["codec_hash"],diagnostic_codec=bool(m.get("diagnostic_codec",False)),
            step=step,seed=a.seed,batch=a.batch,window_rng=train_set.rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    preview=None
    if a.codec:
        if file_hash(a.codec)!=m["codec_hash"]: raise ValueError("Preview codec does not match cached latents")
        preview=load_codec(a.codec,a.device)
    print(f"Train/validation recordings: {len({r['source'] for r in tr})}/{len({r['source'] for r in va})}; context={n*HOP/SR:.2f}s; parameters={sum(p.numel() for p in model.parameters()):,}",flush=True)
    bf16 = a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    initial_step=step
    last_save=time.monotonic()
    progress=Progress(step,a.steps,start,a.minutes,a.progress_every)
    monitor=Monitor(a.checkpoint,step,not a.no_tensorboard,a.logdir)
    monitor.text("run/config",json.dumps(vars(a),default=str,indent=2),step)
    stop,previous=stop_handler()
    while training_active(a,step,start,stop):
        model.train()
        x = (train_set.batch(a.batch).to(a.device)-mean)/std
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=bf16):
            loss = flow_loss(model,x,time_distribution=a.time_distribution)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        step += 1
        ema.update(model,step)
        eta=progress.report(step,a.every,last_save)
        if step==initial_step+1 or step%a.log_every==0 or eta is not None:
            monitor.scalars(step,**{"train/loss":loss.item(),"train/lr":opt.param_groups[0]["lr"]})
        if eta is not None:
            print(f"flow loss={loss.item():.5f}",flush=True)
            monitor.scalars(step,**{"performance/"+k:v for k,v in eta.items() if k!="step"})
        if step == initial_step+1 or step % a.every == 0 or time.monotonic()-last_save>=300 or not training_active(a,step,start,stop):
            model.eval()
            with torch.no_grad():
                g = torch.Generator(device=a.device).manual_seed(a.seed+3)
                v = flow_loss(ema.model,fixed,g).item()
                diagnostics=validate_flow(ema.model,fixed,a.seed+11)
                history=validate_history(ema.model,history_fixed,SR/HOP,a.seed+13)
            mem = torch.cuda.max_memory_allocated(a.device)/2**30 if a.device.startswith("cuda") else 0
            print(f"step={step} loss={loss.item():.5f} val={v:.5f} elapsed={(time.monotonic()-start)/60:.2f}min steps/s={(step-initial_step)/max(time.monotonic()-start,.001):.2f} peakVRAM={mem:.2f}GiB",flush=True)
            checkpoint()
            append_log(a.checkpoint,dict(step=step,loss=loss.item(),val=v,elapsed_seconds=time.monotonic()-start,peak_vram_gib=mem))
            monitor.scalars(step,**{"validation/loss":v,"performance/peak_vram_gib":mem})
            monitor.scalars(step,**{"flow_validation/"+k:v for k,v in diagnostics.items()})
            monitor.scalars(step,**{"history_validation/"+k:float(np.mean(v)) for k,v in history.items()})
            print(f"EMA validation: noise .90={diagnostics['unconditional/t0.90']:.4f}; Gaussian baseline={diagnostics['gaussian_baseline/t0.90']:.4f}"+(f"; correct-vs-reversed prefix gain={diagnostics['prefix_gain/t0.90']:+.4f}" if "prefix_gain/t0.90" in diagnostics else ""),flush=True)
            if preview is not None:
                xgen=sample(ema.model,n,a.preview_steps,a.seed+7,a.device)
                monitor.scalars(step,**{"generated_latents/"+k:v for k,v in temporal_features(xgen[None],SR/HOP).items()})
                monitor.scalars(step,**{"reference_latents/"+k:v for k,v in temporal_features(fixed,SR/HOP).items()})
                z=(xgen*std+mean).T.cpu().numpy()
                out=Path(a.checkpoint).parent/(Path(a.checkpoint).stem+"-samples")
                generated=decode(preview,z)
                write_audio(out/f"step-{step}.wav",generated)
                monitor.audio("audio/generated",generated,SR,step)
            last_save=time.monotonic()
            auto_publish()
    checkpoint()
    monitor.close()
    auto_publish(force=True)
    signal.signal(signal.SIGINT,previous)
    print(f"Saved {a.checkpoint} at step {step}",flush=True)


@torch.inference_mode()
def sample(model,n,steps,seed,device,prefix=None,solver="euler"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1,n,model.dim),generator=g,device=device)
    known=None
    if prefix is not None:
        if not model.conditional: raise ValueError("Continuation requires a prefix-conditioned prior")
        if prefix.ndim!=2 or prefix.shape[1]!=model.dim or not 0<prefix.shape[0]<n or prefix.shape[0]%model.patch:
            raise ValueError("Prefix must be patch-aligned and shorter than context")
        known=torch.arange(n,device=device)[None,:]<prefix.shape[0]
        prefix=prefix.to(device)
        x[0,:len(prefix)]=prefix
    if solver not in ("euler","heun"): raise ValueError("Unknown solver")
    def velocity(v,t): return model(v,t,known) if known is not None else model(v,t)
    for i in range(steps,0,-1):
        t=torch.full((1,),i/steps,device=device)
        v=velocity(x,t)
        proposal=x-v/steps
        if prefix is not None: proposal[0,:len(prefix)]=prefix
        if solver=="heun":
            v2=velocity(proposal,torch.full_like(t,(i-1)/steps))
            x=x-(v+v2)/(2*steps)
        else: x=proposal
        if prefix is not None: x[0,:len(prefix)]=prefix
    return x[0]


@torch.inference_mode()
def sample_session(model,context,total,overlap,steps,seed,device,solver="euler"):
    if total<=context: return sample(model,context,steps,seed,device,solver=solver)[:total]
    if not model.conditional: raise ValueError("Long generation requires a prefix-conditioned prior; retrain prior only")
    if not 0<overlap<context or overlap%model.patch: raise ValueError("Invalid continuation overlap")
    first=sample(model,context,steps,seed,device,solver=solver)
    parts=[first]; length=context; previous=first; i=1
    while length<total:
        current=sample(model,context,steps,seed+i,device,previous[-overlap:],solver=solver)
        fresh=current[overlap:]
        parts.append(fresh);length+=len(fresh);previous=current;i+=1
        print(f"Generated {min(length,total)}/{total} latent frames",flush=True)
    return torch.cat(parts,0)[:total]


def generate(a):
    ck = torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    geometry(ck["sample_rate"],ck["hop"],ck["dim"])
    if file_hash(a.codec)!=ck["codec_hash"]: raise ValueError("Prior requires exact codec checkpoint used for caching")
    if ck["step"] < 1:
        raise ValueError("Checkpoint has no training updates")
    model = build_prior(ck["config"]).to(a.device)
    using_ema="ema" in ck and not a.raw_weights
    model.load_state_dict(ck["ema"] if using_ema else ck["model"])
    model.eval()
    context=ck["frames"]
    total=frames(a.seconds) if a.seconds is not None else context
    overlap=max(model.patch,min(context-model.patch,round(a.overlap*SR/HOP/model.patch)*model.patch))
    x=sample_session(model,context,total,overlap,a.steps,a.seed,a.device,solver=a.solver)
    z=(x*ck["std"]+ck["mean"]).T.cpu().numpy()
    del model,ck
    if not np.isfinite(z).all():
        raise RuntimeError("Nonfinite generated latents")
    ae = load_codec(a.codec,a.device)
    y = decode_blocks(ae,z)
    if a.seconds is not None:
        y = y[:round(a.seconds*SR)]
    p = Path(a.output)
    write_audio(p,y)
    np.save(p.with_suffix(".latents.npy"),z)
    atomic_json(p.with_suffix(".json"),dict(codec="rave-offline-v1",codec_hash=file_hash(a.codec),hop=HOP,sample_rate=SR,
        seconds=len(y)/SR,seed=a.seed,sampling_steps=a.steps,solver=a.solver,ema_weights=using_ema,context_frames=context,continuation_overlap_frames=overlap if total>context else 0,checkpoint=str(Path(a.checkpoint).resolve()),
        latent_file=p.with_suffix(".latents.npy").name))


def probe_codec(a):
    ae=load_codec(a.codec,a.device)
    m,fingerprint=manifest(a.cache,"pcm-v1")
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    if ck["cache"]!=fingerprint: raise ValueError("Probe requires original PCM cache")
    n=frames(a.seconds)*HOP
    tr,va=split_entries(m["entries"],n,a.seed,set(ck["holdout"]))
    report=analyze_latent_readout(ae,a.cache,tr,va,a.seconds,a.per_source,a.seed,encode_blocks)
    report.update(sample_rate=SR,hop=HOP,dim=DIM,step=ck["step"],clips={})
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"report.json",report)
    print(f"Saved {out/'report.json'}: {report['train_sources']} train / {report['holdout_sources']} held-out sources",flush=True)


def capacity_test(a):
    """Fit a small, fixed set of real training excerpts. Not a validation score."""
    from hq_codec import RATIOS
    if a.steps is None and a.minutes is None:raise ValueError("Supply --steps or --minutes for a bounded capacity test")
    m,fingerprint=manifest(a.cache,"pcm-v1")
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    ae=build_codec(codec_config(a,m["sample_rate"])).to(a.device)
    geometry(ae.sr,ae.hop,ae.dim)
    # Same sample boundaries for all tested latent rates at this sample rate.
    alignment=16*math.prod(RATIOS[SR])
    n=math.ceil(a.seconds*SR/alignment)*alignment
    score_n=math.floor(a.score_seconds*SR/alignment)*alignment
    if score_n<alignment or n-score_n<2*ae.valid_margin:
        raise ValueError("Increase --seconds or reduce --score-seconds to cover valid context")
    tr,va=split_entries(m["entries"],n,a.seed)
    selected=choose_clips(a.cache,tr,n,a.clips,a.seed+991)
    if a.transient_challenge:
        # The scored center must actually contain the events under test.
        # Selection uses source PCM only, identical across architectures.
        candidates=choose_clips(a.cache,tr,n,a.clips*8,a.seed+991)
        start=(n-score_n)//2
        def rank(item):
            clip,meta=item
            x=clip[:,start:start+score_n].T
            q=microtransient_metrics(x,x,SR)
            return sum(v["reference_sub_half_ms_events"] for v in q),sum(v["reference_events"] for v in q)
        ranked=sorted(candidates,key=rank,reverse=True)
        selected=[];used=set()
        for item in ranked:
            if len(selected)>=a.clips:break
            if item[1]["source"] not in used:
                selected.append(item);used.add(item[1]["source"])
        for item in ranked:
            if len(selected)>=a.clips:break
            if not any(item is v for v in selected):selected.append(item)
        print("Transient challenge source event counts:",[rank(v) for v in selected],flush=True)
        if not selected or sum(rank(v)[0] for v in selected)==0:
            raise ValueError("No sub-0.5ms source events in candidate excerpts; use a more transient-rich PCM cache")
    if not selected:raise ValueError("No eligible clips")
    out=Path(a.output)
    if out.exists() and any(out.iterdir()) and not a.resume:raise ValueError("Use a new capacity-test directory or --resume")
    out.mkdir(parents=True,exist_ok=True)
    train=torch.from_numpy(np.stack([audio for audio,_ in selected]))
    lossfn=build_loss(ae)
    opt=torch.optim.AdamW(ae.parameters(),lr=a.lr)
    rng=random.Random(a.seed+17)
    center=slice((n-score_n)//2,(n+score_n)//2)
    bf16=a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    if a.device.startswith("cuda"):torch.cuda.reset_peak_memory_stats(a.device)
    reports=[]
    start=time.monotonic()
    elapsed_before=0.
    step=0
    state_path=out/"capacity-state.pt"
    settings=dict(config=ae.config,cache=fingerprint,seed=a.seed,seconds=a.seconds,score_seconds=a.score_seconds,clips=a.clips,batch=a.batch,lr=a.lr)
    if a.transient_challenge:settings["transient_challenge"]=True
    @torch.no_grad()
    def snapshot(step):
        ae.eval()
        rows=[]
        for i,(audio,meta) in enumerate(selected):
            x=torch.from_numpy(audio[None]).to(a.device)
            y=ae.decode(ae.encode(x),noise=False)
            ref=audio[:,center].T
            rec=y[0,:,center].float().cpu().numpy().T
            label=f"clip-{i+1:02d}"
            if step==0:write_audio(out/(label+".reference.wav"),ref)
            write_audio(out/(label+f".step-{step}.wav"),rec)
            rows.append(dict(meta,metrics=audio_metrics(ref,rec,SR),
                transient=transient_fingerprint(ref,rec,SR),microtransient=microtransient_metrics(ref,rec,SR),objective=float(lossfn(x,y))))
        reports.append(dict(step=step,clips=rows))
        atomic_json(out/"report.json",dict(kind="capacity-overfit-v1",cache=fingerprint,config=ae.config,
            seed=a.seed,train_sources=sorted({r["source"] for r in tr}),holdout=sorted({r["source"] for r in va}),
            crop_seconds=n/SR,score_seconds=score_n/SR,latent_frames_per_second=SR/HOP,
            structure_only=True,transient_challenge=a.transient_challenge,snapshots=reports))
        print(f"Overfit step {step}: mean training objective {np.mean([r['objective'] for r in rows]):.5f}",flush=True)
    if a.resume:
        ck=torch.load(state_path,map_location="cpu",weights_only=True)
        if ck["settings"]!=settings:raise ValueError("Capacity resume requires identical settings")
        ae.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);rng.setstate(ck["rng"])
        torch.set_rng_state(ck["torch_rng"])
        if a.device.startswith("cuda"):torch.cuda.set_rng_state(ck["cuda_rng"],a.device)
        step=ck["step"];elapsed_before=ck["elapsed_seconds"];reports=ck["reports"];del ck
    else:snapshot(0)
    stop,previous=stop_handler()
    progress=Progress(step,a.steps,start,a.minutes,10)
    last_snapshot=time.monotonic()
    def save():
        save_checkpoint(state_path,dict(settings=settings,step=step,model=ae.state_dict(),optimizer=opt.state_dict(),rng=rng.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None,elapsed_seconds=elapsed_before+time.monotonic()-start,reports=reports))
    try:
        while training_active(a,step,start,stop):
            ae.train()
            indices=[rng.randrange(len(selected)) for _ in range(a.batch)]
            x=train[indices].to(a.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=x.device.type,dtype=torch.bfloat16,enabled=bf16):
                y,_=ae(x,structure_only=True)
            loss=lossfn(x,y)
            if not torch.isfinite(loss):raise RuntimeError("Nonfinite capacity loss")
            loss.backward()
            nn.utils.clip_grad_norm_(ae.parameters(),5,error_if_nonfinite=True)
            opt.step();step+=1
            progress.report(step,a.every,last_snapshot)
            if step%a.every==0 or time.monotonic()-last_snapshot>=300 or not training_active(a,step,start,stop):
                snapshot(step);save();last_snapshot=time.monotonic()
        if not reports or reports[-1]["step"]!=step:snapshot(step)
        save()
    finally:
        signal.signal(signal.SIGINT,previous)
    print("Capacity test finished; compare same-rate original excerpts, not just loss. Diagnostic state saved for resume; not a generative checkpoint.",flush=True)


def audit_codec(a):
    ae=load_codec(a.codec,a.device)
    m,fingerprint=manifest(a.cache,"pcm-v1")
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    if ck["cache"]!=fingerprint: raise ValueError("Audit requires original PCM cache")
    hq=isinstance(ae,HQCodec)
    n=frames(a.seconds if a.seconds is not None else (6. if hq else 1.3))*HOP
    if hq and n<2*ae.valid_margin+SR//4:raise ValueError("HQ audit needs a longer clip; use --seconds 6 or more")
    _,va=split_entries(m["entries"],n,a.seed,set(ck["holdout"]))
    clips=choose_clips(a.cache,va,n,a.clips,a.seed+101)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    evidence={}
    # Standalone audit never writes a checkpoint or touches the training RNG.
    ae.requires_grad_(False)
    for i,(audio,meta) in enumerate(clips):
        x=torch.from_numpy(audio[None]).to(a.device)
        q=quick_probe(ae,x)
        if a.oracle_steps:
            q["oracle"]=latent_oracle(ae,x,a.oracle_steps,ck.get("spatial_weight",0.) if hq else None)
        evidence[f"clip_{i+1:02d}"]=q
        print(f"Audit clip {i+1}/{len(clips)}: reconstruction {q['original']['relative_error_db']:.2f} dB error; PQMF {q['pqmf_roundtrip_error_db']:.2f} dB; oracle gain {q.get('oracle',{}).get('relative_improvement',0):.3f}",flush=True)
    report=dict(sample_rate=SR,hop=HOP,dim=DIM,step=ck["step"],clips=evidence,synthetic=synthetic_suite(ae))
    atomic_json(out/"report.json",report)
    print(f"Saved {out/'report.json'}",flush=True)


def evaluate(a):
    ae=load_codec(a.codec,a.device)
    m,fingerprint=manifest(a.cache,"pcm-v1")
    ck=torch.load(a.codec,map_location="cpu",weights_only=True)
    if ck["cache"]!=fingerprint: raise ValueError("Evaluation requires the original PCM cache")
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    n=frames(a.seconds)*HOP
    eligible=[r for r in m["entries"] if r["source"] in ck["holdout"] and r["frames"]>=n]
    by_source={}
    for row in eligible: by_source.setdefault(row["source"],[]).append(row)
    if not by_source: raise ValueError("No held-out recording long enough; reduce --seconds")
    rng=random.Random(a.seed)
    sources=sorted(by_source)
    reports=[]
    for i in range(a.clips):
        source=sources[i%len(sources)]
        row=rng.choice(by_source[source])
        pcm=np.load(Path(a.cache)/row["file"],mmap_mode="r")
        offset=rng.randrange(pcm.shape[-1]-n+1)
        ref=np.array(pcm[:,offset:offset+n]).T
        rec=contextual_preview(ae,a.cache,eligible,ref.T,dict(source=source,file=row["file"],offset_samples=row["offset_samples"]+offset))
        tag=f"clip-{i+1:02d}"
        write_audio(out/(tag+".reference.wav"),ref)
        write_audio(out/(tag+".reconstruction.wav"),rec)
        q=audio_metrics(ref,rec,SR)
        reports.append(dict(clip=tag,source=source,start_seconds=(row["offset_samples"]+offset)/SR,diagnostics=diagnose_pair(ref,rec,SR,HOP),**q))
        print(f"{tag}: waveform SNR={q['snr_db']:.2f} dB; stereo ILD error={q['ild_error_db']:.2f} dB",flush=True)
    atomic_json(out/"report.json",dict(sample_rate=SR,codec_hash=file_hash(a.codec),clips=reports,
        average={k:float(np.mean([r[k] for r in reports])) for k in ("snr_db","ild_error_db","rms_error_db","stereo_correlation_error","spectral_log_error_db","local_ild_error_db","local_rms_error_db","local_correlation_error")}))
    print(f"Saved {out/'report.json'}; listen to paired clips, not just metrics")


def inspect_latents(a):
    m,_=read_cache(a.cache)
    report=latent_report(a.cache,m)
    atomic_json(Path(a.output),report)
    print(f"Latent effective rank: {report['train']['effective_rank']:.2f}/{DIM}; held-out: {report['holdout']['effective_rank']:.2f}/{DIM}")


def evaluate_prior(a):
    ck=torch.load(a.checkpoint,map_location="cpu",weights_only=True)
    if ck["step"]<1: raise ValueError("Prior has no training updates")
    m,fingerprint=read_cache(a.cache)
    if fingerprint!=ck["cache"]: raise ValueError("Use the exact latent cache used to train this prior")
    if file_hash(a.codec)!=ck["codec_hash"]: raise ValueError("Wrong codec checkpoint")
    n=ck["frames"]
    _,va=split_entries(m["entries"],n,ck["seed"],set(m["holdout"]))
    model=build_prior(ck["config"]).to(a.device)
    using_ema="ema" in ck and not a.raw_weights
    model.load_state_dict(ck["ema"] if using_ema else ck["model"])
    model.eval()
    mean,std=ck["mean"].to(a.device),ck["std"].to(a.device)
    ae=load_codec(a.codec,a.device)
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    rng=Windows(a.cache,va,n,a.seed+1)
    fixed=(rng.batch(a.clips).to(a.device)-mean)/std
    diagnostics=validate_flow(model,fixed,a.seed+2)
    cohort,sources=history_cohort(a.cache,va,n,a.seed+211,per_source=a.history_per_source)
    history=validate_history(model,(cohort.to(a.device)-mean)/std,SR/HOP,a.seed+13,
                             keep_seconds=(2.,5.,10.,15.))
    per_source={source:{k:float(np.mean([v[i] for i,s in enumerate(sources) if s==source]))
                        for k,v in history.items()} for source in sorted(set(sources))}
    history_report=dict(protocol="older-block-shuffle-v1",block_seconds=2.,protected_seconds=[2,5,10,15],
                        patch_seconds=model.patch*HOP/SR,noise_times=[.9,.99,1.],
                        per_source=per_source,mean={k:float(np.mean(v)) for k,v in history.items()},
                        windows_per_source=a.history_per_source)
    prefix=n//model.patch//2*model.patch
    groups={"reference":[],"generated":[],"shuffled":[]}
    if model.conditional and prefix>0: groups["continued"]=[]
    continuation_pairs=[]
    reports=[]
    for i in range(a.clips):
        ref=fixed[i]
        gen=sample(model,n,a.steps,a.seed+i,a.device,solver=a.solver)
        shuffle_gen=torch.Generator(device=a.device).manual_seed(a.seed+i+10000)
        order=torch.randperm(n//model.patch,device=a.device,generator=shuffle_gen)
        shuffled=ref.reshape(-1,model.patch,DIM)[order].reshape(n,DIM)
        variants={"reference":ref,"generated":gen,"shuffled":shuffled}
        if "continued" in groups:
            variants["continued"]=sample(model,n,a.steps,a.seed+i,a.device,ref[:prefix],solver=a.solver)
            disrupted=shuffle_older_prefix(ref[None,:prefix],model.patch,SR/HOP,seed=a.seed+i+10001)
            if disrupted is not None:
                alternative=sample(model,n,a.steps,a.seed+i,a.device,disrupted[0],solver=a.solver)
                # Restore the identical original prefix for listening comparisons.
                # Only the suffix was generated from the disrupted history.
                alternative=torch.cat((ref[:prefix],alternative[prefix:]),dim=0)
                variants["continued_shuffled_history"]=alternative
                groups.setdefault("continued_shuffled_history",[])
                continuation_pairs.append(dict(clip=i+1,seed=a.seed+i,suffix_delta_rms=float((alternative[prefix:]-variants["continued"][prefix:]).square().mean().sqrt())))
        clip={}
        for label,x in variants.items():
            if not torch.isfinite(x).all(): raise RuntimeError("Nonfinite evaluation sample "+label)
            groups[label].append(x)
            z=(x*std+mean).T.cpu().numpy()
            write_audio(out/f"clip-{i+1:02d}.{label}.wav",decode_blocks(ae,z))
            # Compare unknown suffix separately to avoid flattering the
            # continuation scores with its copied reference prefix.
            clip[label]=temporal_features(x[None,prefix:] if prefix else x[None],SR/HOP)
        reports.append(clip)
    summary={k:temporal_features(torch.stack(v),SR/HOP) for k,v in groups.items()}
    suffix={k:temporal_features(torch.stack(v)[:,prefix:] if prefix else torch.stack(v),SR/HOP) for k,v in groups.items()}
    atomic_json(out/"report.json",dict(checkpoint_hash=file_hash(a.checkpoint),codec_hash=ck["codec_hash"],
        ema_weights=using_ema,context_seconds=n*HOP/SR,prefix_seconds=prefix*HOP/SR,seed=a.seed,
        solver=a.solver,sampling_steps=a.steps,flow_validation=diagnostics,history_validation=history_report,paired_continuations=continuation_pairs,whole_window=summary,
        unknown_suffix=suffix,clips=reports))
    print(f"Saved {out/'report.json'}; shuffled reference is an ordering ablation, not an audio-quality baseline")
    from training_report import auto_publish
    auto_publish(force=True)


def mark(a):
    p = Path(a.audio)
    info = json.loads(p.with_suffix(".json").read_text())
    if not 0 <= a.time <= info["seconds"]:
        raise ValueError("Feedback time outside recording")
    with p.with_suffix(".feedback.jsonl").open("a") as f:
        f.write(json.dumps(dict(audio=str(p.resolve()),time=a.time,score=a.score,
            latent_frame=int(a.time*info["sample_rate"]/info["hop"]),created=time.time(),**info))+"\n")


def positive(s):
    v = float(s)
    if not math.isfinite(v) or v <= 0:
        raise argparse.ArgumentTypeError("Must be finite and > 0")
    return v


def integer(s):
    v = int(s)
    if v <= 0:
        raise argparse.ArgumentTypeError("Must be > 0")
    return v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command",required=True)
    def command(name,fn,device=True):
        q = sub.add_parser(name)
        q.set_defaults(fn=fn)
        if device:
            q.add_argument("--device",default="cuda")
        return q
    q = command("doctor",doctor)
    q.add_argument("--rate",type=int,choices=[12000,24000,48000],default=12000)
    q.add_argument("--architecture",choices=["legacy","hq"],default="legacy")
    q.add_argument("--upsample",choices=["resize","transpose"],help="Fidelity default transpose; preview default resize")
    q.add_argument("--fidelity",action="store_true",help="Fidelity-first HQ: width 96, dim 128, doubled latent rate, full residuals")
    q.add_argument("--transient-dim",type=int,default=None,help="Native 48 kHz fast latent dimensions per subframe; 0 disables branch")
    q.add_argument("--transient-stride",type=int,choices=[32,64,128])
    q.add_argument("--latent-rate-multiplier",type=int,choices=[1,2,4],help="HQ latent rate multiplier; fidelity default 2")
    q.add_argument("--noise-coherence",choices=["real","complex"],default="complex",help="HQ noise cross-spectrum; real preserves early HQ checkpoints")
    q.add_argument("--loss-profile",choices=["legacy","physical","fidelity","fidelity-v2","fidelity-v3","rave"],help="HQ objective: new runs use physical analysis durations; old checkpoints retain their profile")
    q.add_argument("--signal-path",choices=["legacy","scaled","full"],help="Fresh HQ uses scaled residual signal path; old checkpoints retain theirs")
    q.add_argument("--width",type=integer)
    q.add_argument("--dim",type=integer)
    q.add_argument("--depth",type=int,choices=[1,2,3])
    q.add_argument("--batch",type=integer,default=8)
    q.add_argument("--crop",type=positive)
    q.add_argument("--context",type=positive,default=60)
    q.add_argument("--prior-arch",choices=["legacy","dit"])
    q.add_argument("--prior-width",type=integer)
    q.add_argument("--prior-layers",type=integer)
    q.add_argument("--prior-batch",type=integer,default=4)
    q.add_argument("--patch",type=integer,default=4)
    q.add_argument("--steps",type=integer,default=10)
    q.add_argument("--cache",help="Also benchmark actual PCM batches")
    q.add_argument("--phase2",action="store_true",help="Benchmark adversarial refinement as well")
    q.add_argument("--critic-width",type=integer,help="Phase 2 critic width (fidelity 96, preview 16)")
    q.add_argument("--structure-only",action="store_true",help="Benchmark deterministic HQ bootstrap")
    q = command("reconstruct",reconstruct)
    q.add_argument("input"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive,default=30)
    q.add_argument("--allow-mono",action="store_true")
    q = command("ingest",ingest,False)
    q.add_argument("input"); q.add_argument("cache")
    q.add_argument("--rate",type=int,choices=[12000,24000,48000],default=12000)
    q.add_argument("--chunk-seconds",type=positive,default=120)
    q.add_argument("--limit",type=integer)
    q.add_argument("--max-file-minutes",type=positive,help="Cap source duration for cheap experiments")
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--allow-mono",action="store_true")
    q = command("analyze",analyze,False)
    q.add_argument("cache"); q.add_argument("output")
    q = command("degrade",degrade,False)
    q.add_argument("cache"); q.add_argument("output")
    q.add_argument("--bitrates",type=integer,nargs="+",default=[32,48,64,96])
    q.add_argument("--codecs",nargs="+",choices=["opus","mp3","aac"],default=["opus"],help="Synthetic codec corruption types")
    q.add_argument("--seed",type=int,default=42)
    q = command("train-codec",train_codec)
    q.add_argument("cache"); q.add_argument("checkpoint")
    q.add_argument("--seconds",type=positive)
    q.add_argument("--architecture",choices=["legacy","hq"],default="legacy")
    q.add_argument("--upsample",choices=["resize","transpose"],help="Fidelity default transpose; preview default resize")
    q.add_argument("--fidelity",action="store_true",help="Fidelity-first HQ: width 96, dim 128, doubled latent rate, full residuals")
    q.add_argument("--transient-dim",type=int,default=None,help="Native 48 kHz fast latent dimensions per subframe; 0 disables branch")
    q.add_argument("--transient-stride",type=int,choices=[32,64,128])
    q.add_argument("--latent-rate-multiplier",type=int,choices=[1,2,4],help="HQ latent rate multiplier; fidelity default 2")
    q.add_argument("--noise-coherence",choices=["real","complex"],default="complex",help="HQ noise cross-spectrum; real preserves early HQ checkpoints")
    q.add_argument("--signal-path",choices=["legacy","scaled","full"],help="Fresh HQ uses scaled signal path; resume retains saved architecture")
    q.add_argument("--loss-profile",choices=["legacy","physical","fidelity","fidelity-v2","fidelity-v3","rave"],help="HQ objective: new runs use physical analysis durations; old checkpoints retain their profile")
    q.add_argument("--width",type=integer)
    q.add_argument("--dim",type=integer)
    q.add_argument("--depth",type=int,choices=[1,2,3])
    q.add_argument("--batch",type=integer,default=8)
    q.add_argument("--steps",type=integer,help="Optional absolute update limit; default: train until stopped")
    q.add_argument("--minutes",type=positive,help="Optional wall-time limit; default: none")
    q.add_argument("--every",type=integer,default=5000)
    q.add_argument("--validation-minutes",type=positive,default=5,help="Maximum minutes between validation/preview checkpoints; use 20-30 for long HQ runs")
    q.add_argument("--lr",type=positive,help="Base rate: HQ 1e-4, legacy 3e-4; preserve schedule on resume unless changed")
    q.add_argument("--lr-warmup-steps",type=int,help="HQ default 500, legacy 0")
    q.add_argument("--lr-decay-steps",type=int,help="Optional cosine-decay length in updates; default 0 (constant after warmup)")
    q.add_argument("--lr-floor-ratio",type=positive,help="Cosine minimum as fraction of base LR; default .1")
    q.add_argument("--keep-every",type=integer,help="Optionally retain immutable checkpoints at these absolute update milestones")
    q.add_argument("--beta",type=positive)
    q.add_argument("--stochastic-warmup-steps",type=int,help="Ramp posterior and decoder noise to full strength; default 10000 on bootstrap fork, otherwise 0; persisted on resume")
    q.add_argument("--degraded",help="Optional paired lossy-codec degradation cache")
    q.add_argument("--degrade-prob",type=float,default=.35)
    q.add_argument("--spatial-weight",type=float,default=0.,help="Optional extra local binaural loss; use --init-from for an A/B fork")
    q.add_argument("--phase-weight",type=float,help="Extra normalized signed waveform and slope MSE for deterministic A/B probe; default 0, retained on resume")
    q.add_argument("--grid-weight",type=float,help="Extra reference-relative stride modulation penalty on slow and full output; default 0, retained on resume")
    q.add_argument("--init-from",help="Start new codec run from matching existing weights with fresh optimizer")
    q.add_argument("--init-capacity",help="Fork deterministic capacity weights into random-window corpus training on the same PCM cache and split")
    q.add_argument("--structure-only",action="store_true",help="HQ deterministic representation bootstrap: bypass posterior and decoder noise, no KL; later fork with --init-from")
    q.add_argument("--audio-clips",type=integer,help="Override fixed preview count")
    q.add_argument("--rotating-clips",type=integer,help="Override rotating preview count")
    q.add_argument("--audio-seconds",type=positive,help="Override preview duration; default panel is 3, 6, 12 seconds")
    q.add_argument("--no-audit-previews",dest="audit_previews",action="store_false")
    q.add_argument("--preview-from-step",type=integer,help="Pin the exact saved preview excerpts from this step; persists across resumes")
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--progress-every",type=positive,default=10,help="Print live ETA every N seconds")
    q.add_argument("--log-every",type=integer,default=20,help="TensorBoard training scalar interval in optimizer updates")
    q.add_argument("--logdir",help="Override default run-specific TensorBoard directory")
    q.add_argument("--no-tensorboard",action="store_true")
    q.add_argument("--resume",action="store_true")
    q = command("compare-codec-lr",compare_codec_lr)
    q.add_argument("cache"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--rates",type=positive,nargs="+",default=[1e-4,3e-5,1e-5]); q.add_argument("--steps",type=integer,default=300)
    q.add_argument("--per-source",type=integer,default=2); q.add_argument("--seed",type=int,default=42)
    q = command("refine-codec",refine_codec)
    q.add_argument("--deterministic",action="store_true",help="Refine a structure-only codec without introducing stochastic excitation or changing encoder")
    q.add_argument("cache"); q.add_argument("checkpoint"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive); q.add_argument("--batch",type=integer,default=8)
    q.add_argument("--critic-width",type=integer); q.add_argument("--warmup",type=int,default=500)
    q.add_argument("--lr",type=positive,default=1e-4); q.add_argument("--adv-weight",type=positive); q.add_argument("--fm-weight",type=positive)
    q.add_argument("--discriminator-every",type=integer,help="Default HQ 2, legacy 1")
    q.add_argument("--minutes",type=positive,help="Optional wall-time limit; default: none"); q.add_argument("--steps",type=integer,help="Optional absolute update limit; default: train until stopped")
    q.add_argument("--every",type=integer,default=500); q.add_argument("--seed",type=int,default=42)
    q.add_argument("--keep-every",type=integer,help="Retain immutable refinement checkpoints at validation milestones")
    q.add_argument("--audio-clips",type=integer); q.add_argument("--rotating-clips",type=integer); q.add_argument("--audio-seconds",type=positive)
    q.add_argument("--no-audit-previews",dest="audit_previews",action="store_false")
    q.add_argument("--preview-from-step",type=integer,help="Pin the exact saved preview excerpts from this step; persists across resumes")
    q.add_argument("--progress-every",type=positive,default=10); q.add_argument("--log-every",type=integer,default=20)
    q.add_argument("--logdir"); q.add_argument("--no-tensorboard",action="store_true"); q.add_argument("--resume",action="store_true")
    q = command("probe-codec",probe_codec)
    q.add_argument("cache"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive,default=6); q.add_argument("--per-source",type=integer,default=3); q.add_argument("--seed",type=int,default=42)
    q = command("capacity-test",capacity_test)
    q.set_defaults(architecture="hq",fidelity=True)
    q.add_argument("cache"); q.add_argument("output")
    q.add_argument("--steps",type=integer)
    q.add_argument("--minutes",type=positive,help="Wall-time budget for this invocation")
    q.add_argument("--resume",action="store_true")
    q.add_argument("--transient-challenge",action="store_true",help="Select source excerpts with verified sparse sub-millisecond pulses")
    q.add_argument("--seconds",type=positive,default=6)
    q.add_argument("--score-seconds",type=positive,default=1)
    q.add_argument("--clips",type=integer,default=4)
    q.add_argument("--batch",type=integer,default=1)
    q.add_argument("--every",type=integer,default=1000)
    q.add_argument("--lr",type=positive,default=1e-4)
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--width",type=integer); q.add_argument("--dim",type=integer)
    q.add_argument("--depth",type=int,choices=[1,2,3])
    q.add_argument("--upsample",choices=["resize","transpose"])
    q.add_argument("--transient-dim",type=int,default=None,help="Native 48 kHz fast latent dimensions per subframe; 0 disables branch")
    q.add_argument("--transient-stride",type=int,choices=[32,64,128])
    q.add_argument("--latent-rate-multiplier",type=int,choices=[1,2,4])
    q.add_argument("--noise-coherence",choices=["real","complex"],default="complex")
    q.add_argument("--loss-profile",choices=["legacy","physical","fidelity","fidelity-v2","fidelity-v3","rave"])
    q.add_argument("--signal-path",choices=["legacy","scaled","full"])
    q = command("audit-codec",audit_codec)
    q.add_argument("cache"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive,help="Default HQ 6 seconds, legacy 1.3"); q.add_argument("--clips",type=integer,default=3)
    q.add_argument("--oracle-steps",type=int,default=60); q.add_argument("--seed",type=int,default=42)
    q = command("evaluate",evaluate)
    q.add_argument("cache"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive,default=15); q.add_argument("--clips",type=integer,default=6); q.add_argument("--seed",type=int,default=42)
    q = command("inspect-latents",inspect_latents,False)
    q.add_argument("cache"); q.add_argument("output")
    q = command("prepare",prepare)
    q.add_argument("input"); q.add_argument("cache")
    q.add_argument("--codec",required=True)
    q.add_argument("--min-seconds",type=positive,default=15)
    q.add_argument("--diagnostic-codec",action="store_true",help="Explicitly allow a frozen unfinished codec for disposable prior tests")
    q.add_argument("--resume",action="store_true",help="Continue partially prepared latent cache")
    q = command("train",train)
    q.add_argument("cache"); q.add_argument("checkpoint")
    q.add_argument("--seconds",type=positive,default=60)
    q.add_argument("--steps",type=integer,help="Optional absolute update limit; default: train until stopped")
    q.add_argument("--minutes",type=positive,help="Optional wall-time limit; default: none")
    q.add_argument("--prior-arch",choices=["legacy","dit"])
    q.add_argument("--diagnostic-codec",action="store_true",help="Explicitly allow a diagnostic latent cache")
    q.add_argument("--width",type=integer)
    q.add_argument("--layers",type=integer)
    q.add_argument("--patch",type=integer,default=4)
    q.add_argument("--codec",help="Exact codec checkpoint; enables periodic generated audio previews")
    q.add_argument("--preview-steps",type=integer,default=16)
    q.add_argument("--unconditional",action="store_true",help="Disable prefix conditioning for baseline comparison")
    q.add_argument("--time-distribution",choices=["uniform","logit-normal"],default="uniform")
    q.add_argument("--ema-decay",type=float,default=.999)
    q.add_argument("--batch",type=integer,default=4)
    q.add_argument("--lr",type=positive,default=3e-4)
    q.add_argument("--every",type=integer,default=100)
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--progress-every",type=positive,default=10,help="Print live ETA every N seconds")
    q.add_argument("--log-every",type=integer,default=20,help="TensorBoard training scalar interval in optimizer updates")
    q.add_argument("--logdir",help="Override default run-specific TensorBoard directory")
    q.add_argument("--no-tensorboard",action="store_true")
    q.add_argument("--resume",action="store_true")
    q = command("evaluate-prior",evaluate_prior)
    q.add_argument("cache"); q.add_argument("checkpoint"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--clips",type=integer,default=4); q.add_argument("--steps",type=integer,default=32)
    q.add_argument("--history-per-source",type=integer,default=2,help="Fixed history-ablation windows per eligible held-out source")
    q.add_argument("--seed",type=int,default=42); q.add_argument("--solver",choices=["euler","heun"],default="euler")
    q.add_argument("--raw-weights",action="store_true")
    q = command("generate",generate)
    q.add_argument("checkpoint"); q.add_argument("output"); q.add_argument("--codec",required=True)
    q.add_argument("--seconds",type=positive)
    q.add_argument("--steps",type=integer,default=32)
    q.add_argument("--overlap",type=positive,default=20,help="Known prefix seconds for long continuation")
    q.add_argument("--solver",choices=["euler","heun"],default="euler")
    q.add_argument("--raw-weights",action="store_true",help="Use non-averaged prior weights for comparison")
    q.add_argument("--seed",type=int,default=42)
    q = command("listen",listen,False)
    q.add_argument("audio"); q.add_argument("--port",type=integer,default=8765)
    q = command("mark",mark,False)
    q.add_argument("audio"); q.add_argument("time",type=float)
    q.add_argument("--score",type=int,choices=[-1,0,1,2,3],default=1)
    a = p.parse_args()
    if getattr(a,"fidelity",False) and a.architecture!="hq":p.error("--fidelity requires --architecture hq")
    if a.command=="audit-codec" and a.oracle_steps<0: p.error("--oracle-steps must be nonnegative")
    if a.command=="refine-codec" and a.warmup<0: p.error("--warmup must be nonnegative")
    if a.command=="degrade" and "mp3" in a.codecs and any(b<32 or b>320 for b in a.bitrates): p.error("MP3 test bitrates must be 32–320 kbps")
    if a.command=="train-codec" and (any(v is not None and v<0 for v in (a.lr_warmup_steps,a.lr_decay_steps,a.stochastic_warmup_steps)) or (a.lr_floor_ratio is not None and a.lr_floor_ratio>1)): p.error("Invalid learning-rate schedule")
    if a.command=="train-codec" and (not math.isfinite(a.spatial_weight) or a.spatial_weight<0): p.error("--spatial-weight must be finite and nonnegative")
    if a.command=="train-codec" and a.resume and a.init_from: p.error("Choose --resume or --init-from, not both")
    if a.command=="train-codec" and not 0<=a.degrade_prob<=1: p.error("--degrade-prob must be 0..1")
    if a.command=="train" and not 0<=a.ema_decay<1: p.error("--ema-decay must be in [0,1)")
    if a.command == "train" and a.width is not None and a.width % 32:
        p.error("--width must be a multiple of 32")
    if getattr(a,"device","cpu").startswith("cuda") and not torch.cuda.is_available():
        p.error("CUDA unavailable; fix PyTorch CUDA installation or explicitly pass --device cpu")
    a.fn(a)


if __name__ == "__main__":
    main()
