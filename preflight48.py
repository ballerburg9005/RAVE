"""Real-data, full-width 48 kHz preflight. Tests the exact trainer, not a proxy.
Writes disposable checkpoints/previews to a new directory; no production
checkpoint or input cache is modified. This tests execution, not fidelity.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--batch",type=int,default=2)
    p.add_argument("--transient-dim",type=int,default=0)
    p.add_argument("--transient-stride",type=int,choices=[32,64,128],default=64)
    p.add_argument("--phase2",action="store_true",help="Also run full-size 13-critic phase 2")
    p.add_argument("--phase2-batch",type=int,default=1)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if min(a.batch,a.phase2_batch)<1 or a.transient_dim<0:p.error("Invalid batch or transient dimension")
    cache=a.cache.resolve()
    output=a.output.resolve()
    if output==cache or cache in output.parents:p.error("Output must be separate from PCM cache")
    if output.exists() and any(output.iterdir()):p.error("Use an empty preflight output directory")
    manifest=json.loads((cache/"manifest.json").read_text())
    if manifest.get("kind")!="pcm-v1" or manifest.get("sample_rate")!=48000:p.error("Expected native-rate 48 kHz PCM cache")
    if len({x["source"] for x in manifest["entries"]})<2:p.error("Need independent training and holdout recordings")
    # Scan all cache entries before the expensive job, not merely a random
    # minibatch. Bounded slices keep the working set small.
    seen=set()
    for row in manifest["entries"]:
        name=row["file"]
        path=(cache/name).resolve()
        if cache not in path.parents or name in seen:raise ValueError("Invalid or duplicate PCM cache path "+name)
        seen.add(name)
        x=np.load(path,mmap_mode="r",allow_pickle=False)
        if x.dtype!=np.float32 or x.shape!=(2,row["frames"]):raise ValueError("Invalid PCM geometry "+name)
        for i in range(0,x.shape[-1],48000*30):
            if not np.isfinite(x[:,i:i+48000*30]).all():raise ValueError("Nonfinite PCM "+name)
        del x
    print(f"Verified {len(seen)} PCM chunks at 48 kHz",flush=True)
    output.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(output).free
    if free<8*2**30:p.error("Need at least 8 GiB free for the full model test and temporary checkpoint copies")
    script=Path(__file__).resolve().with_name("asmr.py")
    bootstrap=output/"bootstrap.pt";full=output/"full.pt";refined=output/"refined.pt"
    common=["--architecture","hq","--fidelity","--batch",str(a.batch),"--every","1000","--validation-minutes","30","--device",a.device]
    if a.transient_dim:common.extend(["--transient-dim",str(a.transient_dim),"--transient-stride",str(a.transient_stride)])
    durations={}
    def run(name,*args):
        start=time.monotonic()
        command=[sys.executable,"-u",str(script),*map(str,args)]
        print("\nPREFLIGHT "+name+": "+" ".join(command),flush=True)
        subprocess.run(command,check=True)
        durations[name]=time.monotonic()-start
    def check(path,step,structure,scale):
        ck=torch.load(path,map_location="cpu",weights_only=True)
        cfg=ck["config"]
        expected=dict(sr=48000,width=96,dim=128,depth=3,architecture="hq",upsample="transpose",
                      noise_coherence="complex",loss_profile="fidelity-v2",signal_path="full",fidelity=True,latent_rate_multiplier=2)
        if a.transient_dim:expected.update(transient_dim=a.transient_dim,transient_stride=a.transient_stride,loss_profile="fidelity-v3")
        if cfg!=expected or ck["step"]!=step or ck.get("structure_only",False)!=structure or ck.get("stochastic_scale",1.)!=scale:
            raise RuntimeError("Unexpected full-width checkpoint geometry or stage")
        if not all(torch.isfinite(v).all() for v in ck["model"].values() if v.is_floating_point()):
            raise RuntimeError("Nonfinite checkpoint weights")
        path_audio=path.parent/(path.stem+"-samples")/f"step-{step}.wav"
        x,sr=sf.read(path_audio,always_2d=True,dtype="float32")
        if sr!=48000 or x.shape[1]!=2 or not np.isfinite(x).all() or not np.any(x):
            raise RuntimeError("Invalid native-rate preview "+str(path_audio))
        print(f"Verified {path.name}, step={step}, native stereo preview, peak={np.abs(x).max():.5f}",flush=True)
        if a.transient_dim:
            from hq_codec import HQCodec
            model=HQCodec(**cfg)
            model.load_state_dict(ck["model"])
            model.eval()
            model.stochastic_scale=scale
            # Validate both rate streams and ensure the fast branch changes
            # audio even with the same slow latent and noise disabled.
            with torch.no_grad():
                z=model.encode(torch.from_numpy(x[:model.hop*8].T.copy())[None])
                expected_dim=128+a.transient_dim*(model.hop//a.transient_stride)
                if z.shape!=(1,expected_dim,8):raise RuntimeError("Incorrect packed fast latent shape")
                base=z.clone();base[:,128:]=0
                y=model.decode(z,noise=False);y0=model.decode(base,noise=False)
                if y.shape!=(1,2,model.hop*8) or not torch.isfinite(y).all() or torch.equal(y,y0):
                    raise RuntimeError("Transient renderer is disconnected or invalid")
            del model
        del ck
    run("deterministic optimizer and preview","train-codec",cache,bootstrap,*common,"--structure-only","--steps",1)
    check(bootstrap,1,True,1.)
    run("exact resume","train-codec",cache,bootstrap,*common,"--structure-only","--steps",2,"--resume")
    check(bootstrap,2,True,1.)
    # Short ramp ONLY for this disposable test so the full stochastic/noise
    # branches are exercised immediately. Production retains long warmups.
    run("stochastic transition","train-codec",cache,full,*common,"--init-from",bootstrap,
        "--stochastic-warmup-steps",1,"--steps",1)
    check(full,1,False,1.)
    if a.phase2:
        run("full-width critics","refine-codec",cache,refined,"--codec",full,"--batch",a.phase2_batch,
            "--warmup",0,"--steps",1,"--device",a.device)
        ck=torch.load(refined,map_location="cpu",weights_only=True)
        original=torch.load(full,map_location="cpu",weights_only=True)
        if not all(torch.equal(v,ck["model"][k]) for k,v in original["model"].items() if k.startswith("encoder.")):
            raise RuntimeError("Refinement changed frozen encoder")
        if not all(torch.isfinite(v).all() for v in ck["model"].values() if v.is_floating_point()):
            raise RuntimeError("Nonfinite refined weights")
        del ck,original
    (output/"preflight-passed.json").write_text(json.dumps(dict(status="passed",sample_rate=48000,batch=a.batch,
        phase2=a.phase2,phase2_batch=a.phase2_batch,transient_dim=a.transient_dim,transient_stride=a.transient_stride,durations_seconds=durations),indent=2))
    print("\nPREFLIGHT PASSED: full-width real-data training, resume, stochastic transition and previews. No perceptual quality guarantee.",flush=True)


if __name__=="__main__":
    main()
