"""TensorBoard telemetry, separate from checkpoints and model architecture."""
import io
import json
from pathlib import Path
import numpy as np
import soundfile as sf

def browser_audio(x,sr):
    """Playback-only high-quality stereo resampling; never changes source WAVs."""
    from scipy.signal import resample_poly
    from math import gcd
    x=np.asarray(x,dtype=np.float32)
    if x.ndim==1:x=x[:,None]
    if x.ndim!=2 or x.shape[1] not in (1,2) or not np.isfinite(x).all():
        raise ValueError("Expected finite mono or stereo audio")
    target=48000
    if sr!=target:
        g=gcd(sr,target)
        x=resample_poly(x,target//g,sr//g,axis=0,window=("kaiser",12.0))
    return x,target


def browser_gain(*tracks):
    # One common gain across paired tracks, including intersample peaks.
    return min(1.,.999/max(1e-12,*(float(np.abs(x).max()) for x in tracks)))


class Monitor:
    def __init__(self,checkpoint,resume_step=0,enabled=True,logdir=None):
        self.writer=None
        if not enabled: return
        try:
            from torch.utils.tensorboard import SummaryWriter
        except ImportError as e:
            raise RuntimeError("Install TensorBoard in the current environment: pip install tensorboard (or use --no-tensorboard)") from e
        p=Path(checkpoint)
        directory=Path(logdir) if logdir else p.parent/"tensorboard"/p.stem
        existing=directory.exists() and any(directory.glob("events.out.tfevents.*"))
        self.writer=SummaryWriter(str(directory),purge_step=resume_step+1 if existing and resume_step else None,flush_secs=5)
        print(f"TensorBoard log: {directory} (tensorboard --logdir {directory.parent})",flush=True)
        # Import sparse historical metrics and existing previews once on first use.
        if resume_step and not existing:
            history=p.with_suffix(".metrics.jsonl")
            if history.exists():
                for line in history.read_text().splitlines():
                    try:
                        d=json.loads(line)
                        step=int(d.pop("step"))
                        if step>resume_step: continue
                        self.scalars(step,**{("validation/loss" if k=="val" else "train/"+k if k in ("loss","recon","kl") else "performance/"+k):v for k,v in d.items() if isinstance(v,(float,int))})
                    except (ValueError,KeyError,TypeError): continue
            samples=p.parent/(p.stem+"-samples")
            ref=samples/"reference.wav"
            for f in sorted(samples.glob("step-*.wav")):
                try: step=int(f.stem.split("-")[1])
                except ValueError: continue
                if step>resume_step: continue
                x,sr=sf.read(f,always_2d=True,dtype="float32")
                paired=samples/f"step-{step}.reference.wav"
                if not paired.exists():
                    # Older layouts use a fixed reference. Only import a
                    # pair when its geometry matches, never guess a rotating ref.
                    paired=next((p for p in (samples/"legacy-reference.wav",samples/"pre-combined-reference.wav",ref)
                                 if p.exists() and sf.info(p).frames==len(x) and sf.info(p).samplerate==sr),None)
                if paired is not None and paired.exists():
                    original,rate=sf.read(paired,always_2d=True,dtype="float32")
                    if original.shape!=x.shape or rate!=sr: continue
                    self.audio_pair("audio/reference",original,"audio/reconstruction",x,sr,step)
                elif not ref.exists():
                    self.audio("audio/generated",x,sr,step)
            self.writer.flush()

    def scalars(self,step,**values):
        if self.writer is None: return
        for tag,v in values.items():
            if v is not None: self.writer.add_scalar(tag,float(v),step)

    def audio(self,tag,x,sr,step):
        if self.writer is None:return
        x,rate=browser_audio(x,sr)
        self._audio_pcm(tag,x*browser_gain(x),rate,step)

    def audio_pair(self,tag1,x,tag2,y,sr,step):
        if self.writer is None:return
        x,rate=browser_audio(x,sr);y,_=browser_audio(y,sr)
        gain=browser_gain(x,y)
        self._audio_pcm(tag1,x*gain,rate,step)
        self._audio_pcm(tag2,y*gain,rate,step)
        return gain

    def _audio_pcm(self,tag,x,sr,step):
        from tensorboard.compat.proto.summary_pb2 import Summary
        # 48 kHz interleaved PCM16 is widely browser compatible. Deterministic
        # TPDF dither avoids correlated quantization distortion at quiet levels.
        rng=np.random.default_rng(0)
        dither=(rng.random(x.shape,dtype=np.float32)-rng.random(x.shape,dtype=np.float32))/32768.
        pcm=np.clip(np.rint((x+dither)*32768),-32768,32767).astype(np.int16)
        buf=io.BytesIO()
        sf.write(buf,pcm,sr,format="WAV",subtype="PCM_16")
        audio=Summary.Audio(sample_rate=sr,num_channels=x.shape[1],length_frames=x.shape[0],
                            encoded_audio_string=buf.getvalue(),content_type="audio/wav")
        self.writer.file_writer.add_summary(Summary(value=[Summary.Value(tag=tag,audio=audio)]),step)
        self.writer.flush()

    def text(self,tag,value,step):
        if self.writer is not None: self.writer.add_text(tag,value,step)

    def close(self):
        if self.writer is not None: self.writer.close()


def main():
    """Re-export an existing exact disk preview without restarting training."""
    import argparse
    p=argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("wav",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--step",type=int,default=0)
    p.add_argument("--logdir",type=Path,required=True)
    a=p.parse_args()
    if a.logdir.exists() and any(a.logdir.iterdir()):p.error("Use a new empty audio comparison logdir")
    x,sr=sf.read(a.wav,always_2d=True,dtype="float32")
    m=Monitor(a.wav,logdir=a.logdir)
    try:
        if a.reference:
            ref,rate=sf.read(a.reference,always_2d=True,dtype="float32")
            if ref.shape!=x.shape or rate!=sr:raise ValueError("Reference must match geometry")
            m.audio_pair("audio/reference",ref,"audio/reconstruction",x,sr,a.step)
        else:m.audio("audio/generated",x,sr,a.step)
    finally:m.close()


if __name__=="__main__":main()
