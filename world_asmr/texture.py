"""Add compact, train-only artist acoustic signatures to an existing cache.

No raw waveform or per-frame latent is retrieved by the behavior generator.
A texture descriptor summarizes the normalized codec latents over two seconds:
mean, log dispersion, log absolute transition magnitude, and temporal trend.
The original full-rank acoustic stream is unchanged.
"""
import argparse
import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from .data import SR, EVENT, sha, json_write

VERSION=1


def summarize(z, n_events, hop, z_mean=None, z_std=None):
    """Frame-to-event alignment is the same floor(position) rule as renderer."""
    if hop<=0 or n_events<=0 or z.ndim!=2 or len(z)==0:
        raise ValueError("Invalid texture input")
    if (z_mean is None)!=(z_std is None):
        raise ValueError("Supply both latent mean and std, or normalized latents")
    if z_mean is not None:
        z_mean=np.asarray(z_mean,np.float64)
        z_std=np.asarray(z_std,np.float64)
        if z_mean.shape!=(z.shape[1],) or z_std.shape!=z_mean.shape or np.any(z_std<=0):
            raise ValueError("Invalid normalization statistics")
    out=np.empty((n_events,z.shape[1]*4),np.float32)
    for i in range(n_events):
        # Integer arithmetic avoids floating point boundary errors.
        a=(i*EVENT*SR+hop-1)//hop
        b=min(len(z),((i+1)*EVENT*SR+hop-1)//hop)
        if a>=b:
            # A final plan row may refer to a sub-frame sliver of audio.
            a=min(a,len(z)-1);b=a+1
        x=np.asarray(z[a:b],np.float64)
        if z_mean is not None: x=(x-z_mean)/z_std
        if not np.isfinite(x).all(): raise ValueError("Non-finite acoustic descriptor")
        if len(x)>1:
            k=len(x)//2
            motion=np.log1p(np.abs(np.diff(x,axis=0)).mean(0))
            trend=x[k:].mean(0)-x[:k].mean(0)
        else:
            motion=np.zeros(x.shape[1]);trend=motion
        out[i]=np.concatenate((x.mean(0),np.log1p(x.std(0)),motion,trend))
    return out


def fit(rows, dims=32):
    """PCA on standardized moment descriptors, not acoustic codec frames."""
    x=np.asarray(rows,np.float64)
    if x.ndim!=2 or len(x)<3 or dims<1 or not np.isfinite(x).all():
        raise ValueError("Need at least three finite training events")
    mean=x.mean(0)
    scale=np.maximum(x.std(0),1e-3)
    v=(x-mean)/scale
    eig,basis=np.linalg.eigh(v.T@v/max(1,len(v)-1))
    # Exclude numerically null coordinates instead of amplifying them.
    k=min(dims,len(x)-1,x.shape[1],int((eig>1e-7).sum()))
    if k<1: raise ValueError("Texture training events have no variability")
    basis=basis[:,-k:][:,::-1].copy()
    proj=v@basis
    pmean=proj.mean(0)
    pstd=np.maximum(proj.std(0),1e-3)
    return dict(texture_mean=mean,texture_scale=scale,texture_basis=basis,
                texture_proj_mean=pmean,texture_proj_std=pstd)


def transform(rows,stats):
    x=np.asarray(rows,np.float64)
    return ((((x-stats["texture_mean"])/stats["texture_scale"])@stats["texture_basis"]-
              stats["texture_proj_mean"])/stats["texture_proj_std"]).astype(np.float32)


def guide_metrics(normalized_z, plan, hop, stats, full_samples=None):
    """Compare realized texture with requested outline; no paired waveform claim."""
    k=stats["texture_basis"].shape[1]
    n=len(plan)
    if full_samples is not None:
        n=min(n,full_samples//(EVENT*SR))
    if n<1: return {"events":0,"note":"No complete two-second events"}
    q=transform(summarize(normalized_z,n,hop),stats)
    target=np.asarray(plan[:n,-k:],np.float32)
    error=float(np.mean(np.abs(q-target)))
    shifted=None if n<2 else float(np.mean(np.abs(q-np.roll(target,max(1,n//2),axis=0))))
    return dict(events=n,texture_dim=k,aligned_mae=error,shifted_mae=shifted,
                aligned_advantage=None if shifted is None else shifted-error,
                note="Descriptor-space diagnostic only; not a perceptual score or identity guarantee")


def upgrade(cache,out,dims=32,max_fit_events=32768,link_mode="symlink"):
    base=Path(cache).resolve();dest=Path(out).resolve()
    if base==dest or base in dest.parents or dest in base.parents:
        raise ValueError("Choose a new sibling directory outside the source cache")
    if dest.exists(): raise FileExistsError("Texture cache destination must be new")
    if not 1<=dims<=64 or max_fit_events<3: raise ValueError("Invalid texture dimensions / sample limit")
    source=json.loads((base/"dataset.json").read_text())
    if "texture" in source: raise ValueError("Use the original non-texture cache")
    if sha(base/"stats.npz")!=source["stats_sha"]: raise ValueError("Base statistics checksum mismatch")
    st=dict(np.load(base/"stats.npz"))
    hop=source["spec"]["hop"]
    records=source["records"]
    if not any(r["split"]=="train" for r in records) or not any(r["split"]=="val" for r in records):
        raise ValueError("Both train and validation recordings required")
    n_train=sum(len(np.load(base/f"{r['id']}.plan.npy",mmap_mode="r"))
                for r in records if r["split"]=="train")
    stride=max(1,math.ceil(n_train/max_fit_events))
    dest.parent.mkdir(parents=True,exist_ok=True)
    # Stage atomically. Base cache content is never mutated or re-encoded.
    with tempfile.TemporaryDirectory(prefix=".texture-build-",dir=dest.parent) as td:
        stage=Path(td)/"cache";stage.mkdir()
        samples=[]
        for r in records:
            sid=r["id"];zp=base/f"{sid}.z.npy";pp=base/f"{sid}.plan.npy"
            if sha(zp)!=r["z_sha"] or sha(pp)!=r["plan_sha"]:
                raise ValueError(f"Base cache changed: {sid}")
            z=np.load(zp,mmap_mode="r");plan=np.load(pp,mmap_mode="r")
            if plan.shape[1]!=source["plan_dim"] or z.shape[1]!=source["latent_dim"]:
                raise ValueError("Unexpected source cache dimensions")
            desc=summarize(z,len(plan),hop,st["z_mean"],st["z_std"])
            np.save(stage/f"{sid}.moments.npy",desc)
            if r["split"]=="train":
                samples.append(desc[::stride].copy())
            if link_mode=="symlink":
                # Absolute links remain valid after the staging directory is renamed.
                (stage/zp.name).symlink_to(zp)
            elif link_mode=="copy":
                import shutil
                shutil.copy2(zp,stage/zp.name)
            else: raise ValueError("Unknown link mode")
            print("texture summarized",sid,flush=True)
        tex=fit(np.concatenate(samples),dims)
        st.update(tex)
        np.savez(stage/"stats.npz",**st)
        result=[]
        for r0 in records:
            r=dict(r0);sid=r["id"]
            plan=np.load(base/f"{sid}.plan.npy")
            desc=np.load(stage/f"{sid}.moments.npy")
            p=np.concatenate((plan,transform(desc,st)),axis=1).astype(np.float32)
            if not np.isfinite(p).all(): raise ValueError("Non-finite augmented plan")
            np.save(stage/f"{sid}.plan.npy",p)
            (stage/f"{sid}.moments.npy").unlink()
            r["plan_sha"]=sha(stage/f"{sid}.plan.npy")
            result.append(r)
        k=tex["texture_basis"].shape[1]
        d=dict(source)
        d.update(records=result,stats_sha=sha(stage/"stats.npz"),plan_dim=source["plan_dim"]+k,
                 texture=dict(version=VERSION,dim=k,base_plan_dim=source["plan_dim"],
                              base_dataset_sha=sha(base/"dataset.json"),link_mode=link_mode,
                              fit_events=sum(len(x) for x in samples),event_seconds=EVENT))
        json_write(stage/"dataset.json",d)
        json_write(stage/"spec.json",source["spec"])
        # A new directory is committed only after every feature is ready.
        if dest.exists(): raise FileExistsError("Destination appeared during build")
        os.rename(stage,dest)
    print(f"texture cache ready: {source['plan_dim']} + {k} = {d['plan_dim']} plan dimensions; original latent rate unchanged",flush=True)
    return d


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True);p.add_argument("--out",required=True)
    p.add_argument("--dims",type=int,default=32);p.add_argument("--max-fit-events",type=int,default=32768)
    p.add_argument("--copy-latents",action="store_true",help="Independent copy instead of symlinking existing raw latent arrays")
    a=p.parse_args();upgrade(a.cache,a.out,a.dims,a.max_fit_events,"copy" if a.copy_latents else "symlink")


if __name__=="__main__": main()
