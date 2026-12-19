"""Export a short held-out original/reconstruction pair before expensive caching."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from .data import Codec, SR, sha
from .audit import pcm_features,phase_metrics


def main():
    p=argparse.ArgumentParser()
    for k in ("manifest","codec","out"): p.add_argument("--"+k,required=True)
    p.add_argument("--seconds",type=float,default=60);p.add_argument("--offset",type=float,default=0)
    p.add_argument("--id");p.add_argument("--hop",type=int,default=2048);p.add_argument("--margin",type=int,default=96);p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if not 0<a.seconds<=300 or a.offset<0: p.error("Choose a short 0..300 second preview")
    records=json.loads(Path(a.manifest).read_text())
    r=next(r for r in records if r["split"]=="val" and (not a.id or r["id"]==a.id))
    if sha(r["path"])!=r["sha256"]: raise ValueError("Source changed")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    codec=Codec(a.codec,a.device,a.hop,a.margin)
    orig=out/"original.wav";rec=out/"reconstruction.wav"
    subprocess.run(["ffmpeg","-v","error","-n","-ss",str(a.offset),"-i",r["path"],"-t",str(a.seconds),"-ar",str(SR),"-ac","2","-c:a","pcm_f32le",str(orig)],check=True)
    with tempfile.TemporaryDirectory() as td:
        raw=Path(td)/"pcm"
        subprocess.run(["ffmpeg","-v","error","-i",str(orig),"-f","f32le",str(raw)],check=True)
        x=np.memmap(raw,dtype="<f4",mode="r").reshape(-1,2)
        z=codec.encode(x)
        # Same PCM, different chunk boundaries. Large differences mean overlap
        # assumptions need attention; exclude the output quantization entirely.
        alt=codec.encode(x,block=384)
        rel=float(np.sqrt(np.mean((z-alt)**2))/(np.sqrt(np.mean(z*z))+1e-8))
        codec.decode_to(z,rec,samples=len(x))
    f0,p0=pcm_features(orig);f1,p1=pcm_features(rec)
    delta=f1-f0
    print(json.dumps(dict(codec=sha(a.codec),source=r["id"],latent_dim=codec.dim,frames_per_second=SR/codec.hop,margin_frames=codec.margin,
        coordinates_per_second=codec.dim*SR/codec.hop,chunk_boundary_latent_relative_rms=rel,original_peak=p0,reconstruction_peak=p1,
        median_ear_rms_abs_error_db=(np.median(np.abs(delta[:,:2]),0)*20/np.log(10)).tolist(),
        median_interaural_correlation_abs_error=float(np.median(np.abs(delta[:,4]))),
        median_freq_band_abs_error_db=(np.median(np.abs(delta[:,12:20]),0)*10/np.log(10)).tolist(),paired_binaural_phase=phase_metrics(orig,rec)),indent=2))
    print("HEADPHONE GATE: if reconstruction lacks texture, binaural motion or quiet details, STOP before prepare/training.")


if __name__=="__main__": main()
