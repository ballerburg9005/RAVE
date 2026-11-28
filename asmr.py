"""Offline ASMR experiment: stereo codec cache, long-context flow prior and feedback."""
import argparse
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn

SR, HOP, DIM = 44100, 4096, 256
EXT = {".wav", ".flac", ".mp3", ".opus", ".ogg", ".m4a", ".aac",
       ".webm", ".mp4", ".mkv", ".mov", ".avi", ".m4v", ".wma", ".aiff"}


def frames(seconds):
    return max(1, math.ceil(seconds * SR / HOP))


def load_codec(device):
    from stable_audio_3 import AutoencoderModel
    ae = AutoencoderModel.from_pretrained("same-s", device=device)
    if ae.sample_rate != SR:
        raise RuntimeError(f"Unexpected codec sample rate: {ae.sample_rate}")
    return ae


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
            if p.poll() is None:
                p.terminate()
                p.wait()


@torch.inference_mode()
def encode(ae, x):
    n = x.shape[-1] // HOP
    if not n:
        raise ValueError("Audio shorter than one codec frame")
    z = ae.encode(x[:, :n * HOP], SR, chunked=True, chunk_size=128, overlap=32)
    if tuple(z.shape) != (1, DIM, n):
        raise RuntimeError(f"Unexpected SAME shape {tuple(z.shape)}, expected (1,{DIM},{n})")
    if not torch.isfinite(z).all():
        raise RuntimeError("Nonfinite codec latents")
    return z[0].float().cpu().numpy()


@torch.inference_mode()
def decode(ae, z):
    x = ae.decode(torch.as_tensor(z, dtype=torch.float32, device=ae.device)[None],
                  chunked=True, chunk_size=128, overlap=32)
    if x.ndim != 3 or x.shape[:2] != (1, 2) or not torch.isfinite(x).all():
        raise RuntimeError(f"Invalid decoder output {tuple(x.shape)}")
    return x[0].float().cpu().numpy().T


def write_audio(path, x):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Float WAV retains quiet details and makes clipping visible, not hidden.
    sf.write(str(path), x, SR, subtype="FLOAT", format="WAV")
    print(f"{path}: {len(x)/SR:.2f}s, peak={np.abs(x).max():.4f}", flush=True)


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def reconstruct(a):
    ae = load_codec(a.device)
    chunks = audio_chunks(a.input, frames(a.seconds) * HOP, a.allow_mono)
    try:
        x, _ = next(chunks)
    finally:
        chunks.close()
    z = encode(ae, x)
    y = decode(ae, z)
    n = min(len(y), x.shape[-1], round(a.seconds * SR))
    write_audio(a.output, y[:n])
    original = Path(a.output).with_suffix(".reference.wav")
    write_audio(original, x.T.numpy()[:n])


def prepare(a):
    root, out = Path(a.input).resolve(), Path(a.cache)
    if not root.is_dir():
        raise ValueError("Input must be a directory")
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use a new empty cache directory")
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
    random.Random(a.seed).shuffle(paths)
    ae = load_codec(a.device)
    entries, accepted = [], 0
    size = frames(a.chunk_seconds) * HOP
    for path in paths:
        if a.limit and accepted >= a.limit:
            break
        source = str(path.relative_to(root))
        key = hashlib.sha256(source.encode()).hexdigest()[:20]
        staged = []
        try:
            for i, (x, meta) in enumerate(audio_chunks(path, size, a.allow_mono)):
                if x.shape[-1] < frames(a.min_seconds) * HOP:
                    continue
                z = encode(ae, x)
                name = f"{key}-{i:05d}.npy"
                # float16 storage; global stats/training are float32.
                np.save(out / name, z.astype(np.float16))
                staged.append(dict(file=name, source=source, offset_samples=i*size,
                    frames=z.shape[-1], audio=meta))
        except (ValueError, subprocess.CalledProcessError, RuntimeError) as e:
            for row in staged:
                (out / row["file"]).unlink()
            # A decoder/shape/CUDA error must not silently turn into a bad dataset.
            if isinstance(e, RuntimeError) and not str(e).startswith(("FFmpeg failed", "Truncated stereo PCM")):
                raise
            print(f"Skipped {source}: {e}", flush=True)
            continue
        if staged:
            accepted += 1
            entries.extend(staged)
            print(f"{accepted}: {source} ({len(staged)} chunks)", flush=True)
    if not entries:
        raise RuntimeError("No usable stereo recordings")
    atomic_json(out / "manifest.json", dict(codec="same-s", sample_rate=SR,
                hop=HOP, dim=DIM, sources=accepted, entries=entries))


def read_cache(cache):
    cache = Path(cache)
    raw = (cache / "manifest.json").read_bytes()
    m = json.loads(raw)
    if (m["codec"], m["sample_rate"], m["hop"], m["dim"]) != ("same-s", SR, HOP, DIM):
        raise ValueError("Incompatible cache")
    return m["entries"], hashlib.sha256(raw).hexdigest()


def split_entries(entries, n, seed):
    eligible = [r for r in entries if r["frames"] >= n]
    sources = sorted({r["source"] for r in eligible})
    if len(sources) < 2:
        raise ValueError("Need at least two independent recordings long enough for this context")
    random.Random(seed).shuffle(sources)
    holdout = set(sources[:max(1, round(len(sources)*0.15))])
    return ([r for r in eligible if r["source"] not in holdout],
            [r for r in eligible if r["source"] in holdout])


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

    def batch(self, b):
        xs = []
        for row in self.rng.choices(self.rows, weights=self.weights, k=b):
            x = np.load(self.cache/row["file"], mmap_mode="r")
            start = self.rng.randrange(x.shape[1]-self.n+1)
            xs.append(np.array(x[:, start:start+self.n].T, dtype=np.float32))
        return torch.from_numpy(np.stack(xs))


def embedding(t, width):
    f = torch.exp(-math.log(10000)*torch.arange(width//2, device=t.device)/max(1,width//2-1))
    v = t.float()[..., None]*f
    return torch.cat([v.sin(), v.cos()], -1)


class Prior(nn.Module):
    def __init__(self, width=128, layers=4):
        super().__init__()
        if width % 32 or layers < 1:
            raise ValueError("Width must be a positive multiple of 32; layers >= 1")
        self.width = width
        self.input = nn.Linear(DIM, width)
        self.time = nn.Sequential(nn.Linear(width,width), nn.SiLU(), nn.Linear(width,width))
        self.blocks = nn.Sequential(*[nn.TransformerEncoderLayer(
            width, 4, 4*width, dropout=0, activation="gelu",
            batch_first=True, norm_first=True) for _ in range(layers)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,DIM))

    def forward(self, x, t):
        pos = embedding(torch.arange(x.shape[1], device=x.device), self.width)
        h = self.input(x) + pos[None] + self.time(embedding(t*1000,self.width))[:,None]
        return self.output(self.blocks(h))


def flow_loss(model, x, generator=None):
    t = torch.rand(x.shape[0], device=x.device, generator=generator)
    noise = torch.randn(x.shape, device=x.device, generator=generator)
    mix = x*(1-t[:,None,None]) + noise*t[:,None,None]
    return (model(mix,t).float()-(noise-x)).square().mean()


def save_checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+".tmp")
    torch.save(data,tmp)
    tmp.replace(path)


def train(a):
    start = time.monotonic()
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    if a.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(a.device)
    rows, fingerprint = read_cache(a.cache)
    n = frames(a.seconds)
    tr, va = split_entries(rows,n,a.seed)
    mean,std = stats(a.cache,tr)
    mean,std = mean.to(a.device),std.to(a.device)
    config = dict(width=a.width,layers=a.layers)
    model = Prior(**config).to(a.device)
    opt = torch.optim.AdamW(model.parameters(),lr=a.lr)
    train_set = Windows(a.cache,tr,n,a.seed+1)
    val_set = Windows(a.cache,va,n,a.seed+2)
    fixed = (val_set.batch(a.batch).to(a.device)-mean)/std
    step = 0
    if a.resume:
        ck = torch.load(a.checkpoint,map_location=a.device,weights_only=True)
        if (ck["config"],ck["frames"],ck["cache"],ck["seed"],ck["batch"]) != (config,n,fingerprint,a.seed,a.batch):
            raise ValueError("Resume requires identical model, context, cache, seed and batch")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        train_set.rng.setstate(ck["window_rng"])
        torch.set_rng_state(ck["torch_rng"].cpu())
        if a.device.startswith("cuda") and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(),a.device)
    def checkpoint():
        save_checkpoint(a.checkpoint, dict(config=config,frames=n,cache=fingerprint,
            mean=mean.cpu(),std=std.cpu(),model=model.state_dict(),optimizer=opt.state_dict(),
            step=step,seed=a.seed,batch=a.batch,window_rng=train_set.rng.getstate(),
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(a.device) if a.device.startswith("cuda") else None))
    print(f"Train/validation recordings: {len({r['source'] for r in tr})}/{len({r['source'] for r in va})}; context={n*HOP/SR:.2f}s; parameters={sum(p.numel() for p in model.parameters()):,}",flush=True)
    bf16 = a.device.startswith("cuda") and torch.cuda.is_bf16_supported()
    while step < a.steps and (time.monotonic()-start) < a.minutes*60:
        model.train()
        x = (train_set.batch(a.batch).to(a.device)-mean)/std
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda" if a.device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=bf16):
            loss = flow_loss(model,x)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite training loss")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        step += 1
        if step == 1 or step % a.every == 0:
            model.eval()
            with torch.no_grad():
                g = torch.Generator(device=a.device).manual_seed(a.seed+3)
                v = flow_loss(model,fixed,g).item()
            mem = torch.cuda.max_memory_allocated(a.device)/2**30 if a.device.startswith("cuda") else 0
            print(f"step={step} loss={loss.item():.5f} val={v:.5f} elapsed={(time.monotonic()-start)/60:.2f}min peakVRAM={mem:.2f}GiB",flush=True)
            checkpoint()
    checkpoint()
    print(f"Saved {a.checkpoint} at step {step}",flush=True)


@torch.inference_mode()
def sample(model,n,steps,seed,device):
    g = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1,n,DIM),generator=g,device=device)
    for i in range(steps,0,-1):
        t = torch.full((1,),i/steps,device=device)
        x = x-model(x,t)/steps
    return x[0]


def generate(a):
    ck = torch.load(a.checkpoint,map_location=a.device,weights_only=True)
    if ck["step"] < 1:
        raise ValueError("Checkpoint has no training updates")
    if a.seconds is not None and frames(a.seconds)>ck["frames"]:
        raise ValueError("Cannot generate beyond trained context; train a longer prior")
    model = Prior(**ck["config"]).to(a.device)
    model.load_state_dict(ck["model"])
    model.eval()
    x = sample(model,ck["frames"],a.steps,a.seed,a.device)
    z = (x*ck["std"]+ck["mean"]).T.cpu().numpy()
    del model,ck
    if not np.isfinite(z).all():
        raise RuntimeError("Nonfinite generated latents")
    ae = load_codec(a.device)
    y = decode(ae,z)
    if a.seconds is not None:
        y = y[:round(a.seconds*SR)]
    p = Path(a.output)
    write_audio(p,y)
    np.save(p.with_suffix(".latents.npy"),z)
    atomic_json(p.with_suffix(".json"),dict(codec="same-s",hop=HOP,sample_rate=SR,
        seconds=len(y)/SR,seed=a.seed,sampling_steps=a.steps,checkpoint=str(Path(a.checkpoint).resolve()),
        latent_file=p.with_suffix(".latents.npy").name))


def mark(a):
    p = Path(a.audio)
    info = json.loads(p.with_suffix(".json").read_text())
    if not 0 <= a.time <= info["seconds"]:
        raise ValueError("Feedback time outside recording")
    with p.with_suffix(".feedback.jsonl").open("a") as f:
        f.write(json.dumps(dict(audio=str(p.resolve()),time=a.time,score=a.score,
            latent_frame=int(a.time*SR/HOP),created=time.time(),**info))+"\n")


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
            q.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
        return q
    q = command("reconstruct",reconstruct)
    q.add_argument("input"); q.add_argument("output")
    q.add_argument("--seconds",type=positive,default=30)
    q.add_argument("--allow-mono",action="store_true")
    q = command("prepare",prepare)
    q.add_argument("input"); q.add_argument("cache")
    q.add_argument("--chunk-seconds",type=positive,default=120)
    q.add_argument("--min-seconds",type=positive,default=15)
    q.add_argument("--limit",type=integer)
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--allow-mono",action="store_true")
    q = command("train",train)
    q.add_argument("cache"); q.add_argument("checkpoint")
    q.add_argument("--seconds",type=positive,default=60)
    q.add_argument("--steps",type=integer,default=1000)
    q.add_argument("--minutes",type=positive,default=30)
    q.add_argument("--width",type=integer,default=128)
    q.add_argument("--layers",type=integer,default=4)
    q.add_argument("--batch",type=integer,default=4)
    q.add_argument("--lr",type=positive,default=3e-4)
    q.add_argument("--every",type=integer,default=100)
    q.add_argument("--seed",type=int,default=42)
    q.add_argument("--resume",action="store_true")
    q = command("generate",generate)
    q.add_argument("checkpoint"); q.add_argument("output")
    q.add_argument("--seconds",type=positive)
    q.add_argument("--steps",type=integer,default=32)
    q.add_argument("--seed",type=int,default=42)
    q = command("mark",mark,False)
    q.add_argument("audio"); q.add_argument("time",type=float)
    q.add_argument("--score",type=int,choices=[-1,0,1,2,3],default=1)
    a = p.parse_args()
    if a.command == "prepare" and a.chunk_seconds < a.min_seconds:
        p.error("--chunk-seconds must be >= --min-seconds")
    if a.command == "train" and a.width % 32:
        p.error("--width must be a multiple of 32")
    a.fn(a)


if __name__ == "__main__":
    main()
