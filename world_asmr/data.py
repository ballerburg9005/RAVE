"""Lossless-in-processing stereo ingest and aligned behavioral/acoustic cache."""
import argparse
import hashlib
import json
import math
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

SR = 48000
EVENT = 2
MACRO = 8  # events per macro = 16 seconds
PHYS = 40


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(2**20), b""):
            h.update(buf)
    return h.hexdigest()


def json_write(p, x):
    p = Path(p)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(json.dumps(x, indent=2))
    t.replace(p)


def split(src, dest, seed=123, holdout=.15, group_fingerprints=False, fingerprint_seconds=300):
    src, dest = Path(src).resolve(), Path(dest).resolve()
    if dest.exists() or src == dest or src in dest.parents:
        raise ValueError("Use a NEW split directory outside source")
    records, seen = [], set()
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() not in (".mp3", ".wav", ".flac", ".m4a", ".opus", ".ogg"):
            continue
        key = sha(p)
        if key in seen:
            continue
        seen.add(key)
        ch = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", str(p)], text=True).strip()
        if ch != "2":
            print("Skipping non-stereo:", p)
            continue
        records.append(dict(id=key[:24], sha256=key, path=str(p)))
    if not 0 < holdout < 1:
        raise ValueError("Holdout must be between 0 and 1")
    if len(records) < 3:
        raise ValueError("Need at least three distinct stereo source recordings")
    matches=[]
    if group_fingerprints:
        from .fingerprints import group
        matches=group(records,fingerprint_seconds)
    else:
        for r in records: r["group"]=r["id"]
    groups={}
    for r in records: groups.setdefault(r["group"],[]).append(r)
    if len(groups)<3: raise ValueError("Need at least three independent recording groups")
    keys=list(groups);random.Random(seed).shuffle(keys)
    target=max(1,round(len(records)*holdout))
    val_keys=set();n=0
    for k in keys[:-1]:
        if n>=target: break
        val_keys.add(k);n+=len(groups[k])
    for part in ("train", "val"):
        (dest / part).mkdir(parents=True)
    records=[r for k in keys for r in groups[k]]
    for r in records:
        r["split"] = "val" if r["group"] in val_keys else "train"
        p = Path(r["path"])
        (dest / r["split"] / (r["id"] + p.suffix.lower())).symlink_to(p)
    json_write(dest / "manifest.json", records)
    if group_fingerprints: json_write(dest/"fingerprint_matches.json",matches)
    print(f"train={len(records)-n}, held-out={n}, independent groups={len(groups)}")


def physical(x):
    """40 descriptors in original amplitude units; waveform remains untouched."""
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        return np.zeros(PHYS, np.float32)
    e = 1e-12
    l, r = x.T
    rms = np.sqrt(np.mean(x*x, axis=0)+e)
    mid, side = (l+r)*.5, (l-r)*.5
    env = np.sqrt(np.mean(x[:len(x)//480*480].reshape(-1,480,2)**2, axis=(1,2))+e) if len(x)>=480 else rms
    corr = np.mean(l*r)/(rms[0]*rms[1])
    vals = [*np.log(rms), np.log(np.sqrt(np.mean(mid*mid)+e)), np.log(np.sqrt(np.mean(side*side)+e)), corr,
            np.log(np.max(np.abs(x))+e), *np.log(np.quantile(env,[.1,.5,.9])+e),
            np.std(np.log(env+e)), np.mean(np.abs(np.diff(np.log(env+e)))) if len(env)>1 else 0,
            np.log(rms[0]/rms[1])]
    n = 2048
    y = np.pad(x, ((0,(-len(x))%n),(0,0))).reshape(-1,n,2)
    spec = np.fft.rfft(y*np.hanning(n)[None,:,None],axis=1)
    ears = (np.abs(spec)**2).mean(axis=0)/n**2
    cross = (spec[:,:,0]*spec[:,:,1].conj()).mean(axis=0)/n**2
    p = ears.mean(axis=1)
    f = np.fft.rfftfreq(n, 1/SR)
    edges = (0, 150, 500, 1500, 3500, 7000, 11000, 16000, 24001)
    vals.extend(np.log(p[(f>=a)&(f<b)].sum()+e) for a,b in zip(edges,edges[1:]))
    # Per-band interaural levels and coherence preserve binaural cues even
    # when a frozen mono semantic teacher discards them.
    bins = [(f>=a)&(f<b) for a,b in zip(edges,edges[1:])]
    vals.extend(np.log((ears[k,0].sum()+e)/(ears[k,1].sum()+e)) for k in bins)
    vals.extend(np.real(cross[k].sum())/np.sqrt((ears[k,0].sum()+e)*(ears[k,1].sum()+e)) for k in bins)
    gcc = np.fft.irfft(cross/(np.abs(cross)+e),n=n)
    g = np.r_[gcc[-48:],gcc[:49]]
    vals.extend([(int(np.argmax(np.abs(g)))-48)/48, np.max(np.abs(g))])
    if len(x)>=960:
        ear_env = np.sqrt(np.mean(x[:len(x)//480*480].reshape(-1,480,2)**2,axis=1)+e)
        pan = np.log(ear_env[:,0]/ear_env[:,1])
        vals.extend([np.std(pan),pan[len(pan)//2:].mean()-pan[:len(pan)//2].mean()])
    else:
        vals.extend([0.,0.])
    return np.array(vals, np.float32)


def event_features(x, teacher=None, batch=12):
    n = math.ceil(len(x)/(SR*EVENT))
    features = []
    for start in range(0,n,batch):
        raw, clips = [], []
        for i in range(start,min(start+batch,n)):
            a, b = i*SR*EVENT, min(len(x),(i+1)*SR*EVENT)
            raw.append(physical(x[a:b]))
            if teacher is not None:
                # 4-second contextual query centered on each 2-second event.
                lo, hi = a-SR, a+3*SR
                m = np.asarray(x[max(0,lo):min(len(x),hi)]).mean(axis=1)
                m = np.pad(m,(max(0,-lo),max(0,hi-len(x))))
                clips.append(resample_poly(m,1,3).astype(np.float32))
        f = np.stack(raw)
        if teacher is not None:
            f = np.concatenate((f, teacher(np.stack(clips))),axis=1)
        features.append(f)
    return np.concatenate(features)


class Beats:
    def __init__(self, code, checkpoint, device):
        import sys
        import torch
        sys.path.insert(0, str(Path(code).resolve()))
        from BEATs import BEATs, BEATsConfig
        # Only a trusted official checkpoint: this is not a safe arbitrary pickle loader.
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        config = BEATsConfig(ck["cfg"])
        self.model = BEATs(config)
        if getattr(config, "finetuned_model", False):
            raise ValueError("Use non-finetuned BEATs representation checkpoint")
        self.model.load_state_dict(ck["model"])
        self.model = self.model.to(device).eval()
        self.device = device

    def __call__(self, clips):
        import torch
        with torch.inference_mode():
            x = torch.from_numpy(clips).to(self.device)
            h, _ = self.model.extract_features(x, padding_mask=torch.zeros_like(x,dtype=torch.bool))
            if h.ndim != 3:
                raise ValueError("Expected BEATs feature sequence, not classifier")
            return h.mean(1).float().cpu().numpy()


class Codec:
    def __init__(self, path, device="cuda", hop=2048, margin=96):
        import torch
        self.model = torch.jit.load(str(path), map_location=device).eval()
        self.device, self.hop, self.margin = device, hop, margin
        if hasattr(self.model,"sr") and int(self.model.sr)!=SR:
            raise ValueError("Codec sample rate must be 48 kHz")
        if hasattr(self.model,"n_channels") and int(self.model.n_channels)!=2:
            raise ValueError("Codec must be trained stereo")
        if hasattr(self.model,"get_receptive_field"):
            rf = self.model.get_receptive_field()
            self.margin = max(margin,math.ceil(max(abs(int(v)) for v in rf)/hop)+1)
        if not hasattr(self.model,"encode_full") or not hasattr(self.model,"decode_full"):
            raise ValueError("Export non-streaming RAVE 2.4 with full latent API")
        with torch.inference_mode():
            if hasattr(self.model,"set_temperature"):
                self.model.set_temperature(0.)
            x = torch.zeros((1,2,hop*64),device=device)
            z = self.model.encode_full(x)
            if isinstance(z, (tuple,list)):
                raise ValueError("Expected raw tensor from encode_full")
            if z.ndim!=3 or z.shape[-1]!=64:
                raise ValueError(f"Wrong hop or full latent layout: {tuple(z.shape)}")
            y = self.model.decode_full(z)
            if y.shape != x.shape:
                raise ValueError(f"Not a matching stereo codec: {tuple(y.shape)}")
            if not torch.isfinite(z).all() or not torch.isfinite(y).all():
                raise ValueError("Non-finite codec probe")
            self.dim = z.shape[1]

    def encode(self, pcm, block=512):
        import torch
        n = math.ceil(len(pcm)/self.hop)
        out = np.empty((n,self.dim),np.float32)
        with torch.inference_mode():
            for a in range(0,n,block):
                b = min(n,a+block)
                lo,hi = max(0,a-self.margin),min(n,b+self.margin)
                x = np.asarray(pcm[lo*self.hop:hi*self.hop], dtype=np.float32)
                x = np.pad(x,((0,(hi-lo)*self.hop-len(x)),(0,0)))
                z = self.model.encode_full(torch.from_numpy(x.T.copy())[None].to(self.device))
                if z.shape[-1] != hi-lo or not torch.isfinite(z).all():
                    raise ValueError("Invalid codec output")
                out[a:b] = z[0,:,a-lo:b-lo].T.float().cpu().numpy()
        return out

    def decode_to(self, z, path, block=512, samples=None):
        import torch
        # Stream float32 PCM WAV; no peak normalization, clipping, or gains.
        p = subprocess.Popen(["ffmpeg","-v","error","-n","-f","f32le","-ar",str(SR),"-ac","2","-i","pipe:0","-c:a","pcm_f32le",str(path)],stdin=subprocess.PIPE)
        total = min(len(z)*self.hop, samples if samples is not None else len(z)*self.hop)
        try:
            with torch.inference_mode():
                for a in range(0,len(z),block):
                    b = min(len(z),a+block)
                    lo,hi = max(0,a-self.margin),min(len(z),b+self.margin)
                    t = torch.from_numpy(np.asarray(z[lo:hi],np.float32).T.copy())[None].to(self.device)
                    y = self.model.decode_full(t)[0,:, (a-lo)*self.hop:(b-lo)*self.hop].T.float().cpu().numpy()
                    if len(y)!=(b-a)*self.hop or not np.isfinite(y).all():
                        raise ValueError("Invalid decoder output")
                    p.stdin.write(np.ascontiguousarray(y[:max(0,total-a*self.hop)],dtype="<f4").tobytes())
        finally:
            p.stdin.close()
            if p.wait():
                raise RuntimeError("ffmpeg output failed")


def projection(features, dims=48):
    # Feature-only PCA. Fit only on training recordings; preserve all acoustic channels.
    v = np.concatenate(features,axis=0).astype(np.float64)
    phys = v[:,:PHYS]
    extra = v[:,PHYS:]
    if extra.shape[1]:
        em = extra.mean(0)
        centered = extra-em
        _, vectors = np.linalg.eigh(centered.T @ centered / max(1,len(extra)-1))
        basis = vectors[:, -min(dims,len(extra),extra.shape[1]):][:, ::-1]
        v = np.concatenate([phys,(extra-em)@basis],axis=1)
    else:
        em,basis = np.empty(0),np.empty((0,0))
        v = phys
    return dict(teacher_mean=em,basis=basis,mean=v.mean(0),std=np.maximum(v.std(0),1e-4))


def transform(raw, stats):
    v = np.asarray(raw,np.float32)
    if stats["basis"].size:
        v = np.concatenate([v[:,:PHYS],(v[:,PHYS:]-stats["teacher_mean"])@stats["basis"]],axis=1)
    return ((v-stats["mean"])/stats["std"]).astype(np.float32)


def prepare(args):
    root, manifest = Path(args.out), Path(args.manifest)
    root.mkdir(parents=True,exist_ok=True)
    if not args.physical_only and not (args.beats_code and args.beats_weights):
        raise ValueError("Supply both BEATs code and weights, or explicitly --physical-only")
    teacher_id = "physical-only" if args.physical_only else sha(args.beats_weights)
    codec = Codec(args.codec,args.device,args.hop,args.margin)
    code_id=None
    if not args.physical_only:
        h=hashlib.sha256()
        code=Path(args.beats_code)
        for p in sorted(code.rglob("*.py")):
            h.update(str(p.relative_to(code)).encode());h.update(sha(p).encode())
        code_id=h.hexdigest()
    spec = dict(version=2,source_manifest=sha(manifest), codec=sha(args.codec), teacher=teacher_id, teacher_code=code_id, hop=args.hop, sr=SR,event=EVENT, margin=codec.margin)
    if (root/"spec.json").exists() and json.loads((root/"spec.json").read_text())!=spec:
        raise ValueError("Cache provenance mismatch; use new folder")
    json_write(root/"spec.json",spec)
    if (root/"dataset.json").exists():
        previous=json.loads((root/"dataset.json").read_text())
        if previous["spec"]!=spec or sha(root/"stats.npz")!=previous["stats_sha"]:
            raise ValueError("Completed cache metadata is inconsistent")
        for r in previous["records"]:
            sid=r["id"]
            if sha(root/f"{sid}.z.npy")!=r["z_sha"] or sha(root/f"{sid}.plan.npy")!=r["plan_sha"]:
                raise ValueError("Completed cache file changed; use a new cache")
        print("Verified completed dataset; unchanged")
        return
    teacher = None if args.physical_only else Beats(args.beats_code,args.beats_weights,args.device)
    records = json.loads(manifest.read_text())
    for r in records:
        sid = r["id"]
        if (root/f"{sid}.done").exists():
            continue
        if sha(r["path"]) != r["sha256"]:
            raise ValueError("Source changed after split")
        with tempfile.TemporaryDirectory(dir=root) as td:
            p = Path(td)/"raw.pcm"
            subprocess.run(["ffmpeg","-v","error","-i",r["path"],"-map","0:a:0","-ar",str(SR),"-ac","2","-f","f32le",str(p)],check=True)
            pcm = np.memmap(p, dtype="<f4",mode="r").reshape(-1,2)
            if len(pcm)<SR*EVENT:
                raise ValueError(f"Recording too short: {sid}")
            z = codec.encode(pcm)
            q = event_features(pcm,teacher)
            if not np.isfinite(q).all() or not np.isfinite(z).all():
                raise ValueError("Non-finite cache")
            np.save(root/f"{sid}.z.npy",z)
            np.save(root/f"{sid}.raw.npy",q)
            json_write(root/f"{sid}.done",{"samples":len(pcm)})
            del pcm
        print("cached",sid,flush=True)
    train = [r for r in records if r["split"]=="train"]
    # At most roughly 100k feature rows from training; keep all recordings represented.
    stride = max(1,math.ceil(sum(len(np.load(root/f"{r['id']}.raw.npy",mmap_mode="r")) for r in train)/100000))
    stats = projection([np.load(root/f"{r['id']}.raw.npy",mmap_mode="r")[::stride] for r in train])
    n = 0
    s,ss = np.zeros(codec.dim),np.zeros(codec.dim)
    for r in train:
        z = np.load(root/f"{r['id']}.z.npy",mmap_mode="r")
        for a in range(0,len(z),8192):
            v = z[a:a+8192].astype(np.float64)
            n += len(v); s += v.sum(0); ss += (v*v).sum(0)
    stats.update(z_mean=s/n,z_std=np.sqrt(np.maximum(ss/n-(s/n)**2,1e-8)))
    np.savez(root/"stats.npz",**stats)
    for r in records:
        sid = r["id"]
        np.save(root/f"{sid}.plan.npy",transform(np.load(root/f"{sid}.raw.npy"),stats))
        r.update(json.loads((root/f"{sid}.done").read_text()))
        r.update(z_sha=sha(root/f"{sid}.z.npy"),plan_sha=sha(root/f"{sid}.plan.npy"))
    json_write(root/"dataset.json",dict(spec=spec,records=records,stats_sha=sha(root/"stats.npz"),latent_dim=codec.dim,plan_dim=len(stats["mean"])))
    print("dataset ready")


def main():
    p=argparse.ArgumentParser()
    s=p.add_subparsers(dest="cmd",required=True)
    a=s.add_parser("split"); a.add_argument("source"); a.add_argument("out"); a.add_argument("--seed",type=int,default=123); a.add_argument("--holdout",type=float,default=.15); a.add_argument("--group-fingerprints",action="store_true"); a.add_argument("--fingerprint-seconds",type=int,default=300)
    a=s.add_parser("prepare")
    for k in ("manifest","codec","out"): a.add_argument("--"+k,required=True)
    a.add_argument("--beats-code"); a.add_argument("--beats-weights"); a.add_argument("--physical-only",action="store_true")
    a.add_argument("--hop",type=int,default=2048); a.add_argument("--margin",type=int,default=96); a.add_argument("--device",default="cuda")
    args=p.parse_args()
    if args.cmd=="split": split(args.source,args.out,args.seed,args.holdout,args.group_fingerprints,args.fingerprint_seconds)
    else: prepare(args)


if __name__=="__main__":
    main()
