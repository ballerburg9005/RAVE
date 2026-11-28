"""TensorBoard telemetry, separate from checkpoints and model architecture."""
import io
import json
from pathlib import Path
import numpy as np
import soundfile as sf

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
            if ref.exists():
                x,sr=sf.read(ref,always_2d=True,dtype="float32")
                self.audio("audio/reference",x,sr,0)
            for f in sorted(samples.glob("step-*.wav")):
                try: step=int(f.stem.split("-")[1])
                except ValueError: continue
                if step<=resume_step:
                    x,sr=sf.read(f,always_2d=True,dtype="float32")
                    self.audio("audio/reconstruction" if ref.exists() else "audio/generated",x,sr,step)
            self.writer.flush()

    def scalars(self,step,**values):
        if self.writer is None: return
        for tag,v in values.items():
            if v is not None: self.writer.add_scalar(tag,float(v),step)

    def audio(self,tag,x,sr,step):
        if self.writer is None: return
        from tensorboard.compat.proto.summary_pb2 import Summary
        # SummaryWriter.add_audio typically assumes mono. Encode an actual
        # interleaved stereo WAV for the TensorBoard audio plugin instead.
        x=np.asarray(x,dtype=np.float32)
        if x.ndim==1: x=x[:,None]
        buf=io.BytesIO()
        sf.write(buf,np.clip(x,-1,1),sr,format="WAV",subtype="PCM_16")
        audio=Summary.Audio(sample_rate=sr,num_channels=x.shape[1],length_frames=x.shape[0],
                            encoded_audio_string=buf.getvalue(),content_type="audio/wav")
        self.writer.file_writer.add_summary(Summary(value=[Summary.Value(tag=tag,audio=audio)]),step)
        self.writer.flush()

    def text(self,tag,value,step):
        if self.writer is not None: self.writer.add_text(tag,value,step)

    def close(self):
        if self.writer is not None: self.writer.close()
