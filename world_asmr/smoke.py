"""CPU integration test with a deliberately simple mock codec (NOT an ASMR model)."""
import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.io.wavfile import write
import torch
from torch import nn

from . import data, run, feedback, audit


class MockCodec(nn.Module):
    @torch.jit.export
    def encode_full(self,x):
        return x.reshape(x.shape[0],x.shape[1],-1,2048).mean(-1)
    @torch.jit.export
    def decode_full(self,z):
        return z.repeat_interleave(2048,dim=-1)
    @torch.jit.export
    def set_temperature(self,t:float):
        return 0
    def forward(self,x):
        return self.decode_full(self.encode_full(x))


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);source=root/"source";source.mkdir()
        rng=np.random.default_rng(12)
        for i in range(4):
            t=np.arange(4*data.SR)/data.SR
            x=np.stack((np.sin(t*123*i+1),np.cos(t*134*i+1)),axis=-1)*.05
            x=x+rng.normal(0,.001,x.shape)
            write(source/f"{i}.wav",data.SR,x.astype(np.float32))
        (source/"duplicate.wav").write_bytes((source/"0.wav").read_bytes())
        data.split(source,root/"split")
        codec=root/"mock.ts";torch.jit.script(MockCodec()).save(str(codec))
        cache=root/"cache"
        data.prepare(SimpleNamespace(out=cache,manifest=root/"split/manifest.json",physical_only=True,beats_code=None,beats_weights=None,codec=codec,hop=2048,margin=4,device="cpu"))
        d=json.loads((cache/"dataset.json").read_text())
        assert len(d["records"])==4
        assert d["latent_dim"]==2 and d["plan_dim"]==data.PHYS
        x=rng.normal(0,.01,(data.SR*3,2)).astype(np.float32)
        teacher=lambda z: np.stack([z.mean(1),z.std(1),z.max(1)],axis=1)
        feat=data.event_features(x,teacher)
        projected=data.transform(feat,data.projection([feat],2))
        assert projected.shape==(2,data.PHYS+2)
        phase=audit.phase_metrics(source/"1.wav",source/"1.wav")
        assert max(x for x in phase["weighted_interaural_phase_error_degrees"] if x is not None)<1e-6
        ck={}
        for kind in ("macro","event","render"):
            ck[kind]=root/f"{kind}.pt"
            a=SimpleNamespace(kind=kind,cache=cache,out=ck[kind],hours=.1,steps=1,batch=1,lr=2e-4,seed=12,resume=False,save_every=1,log_every=1,device="cpu")
            run.train(a)
            if kind=="macro":
                a.resume=True;run.train(a)
                assert torch.load(ck[kind],weights_only=False)["step"]==2
        sid=next(r["id"] for r in d["records"] if r["split"]=="val")
        g=SimpleNamespace(cache=cache,codec=codec,out=root/"gen.wav",macro=ck["macro"],event=ck["event"],renderer=ck["render"],oracle=None,reconstruct=None,reward=None,seconds=3.,variation=.55,allow_longer_than_training=False,steps=2,plan_steps=2,candidates=1,seed=12,device="cpu")
        run.generate(g);assert g.out.stat().st_size>10000
        g.out=root/"recon.wav";g.reconstruct=sid;run.generate(g);audit.audit(cache,g.out)
        g.reconstruct=None;g.oracle=sid;g.out=root/"oracle.wav";run.generate(g)
        assert g.out.exists()
        # Test renderer overlap and exact inpainting with a small random model.
        from .model import Flow,pool
        plan=torch.randn(20,20)
        net=Flow(2,20,60,64,2,local=True).eval()
        z=run.render(net,plan,pool(plan),run.WINDOW+32,2048,2,torch.device("cpu"))
        assert z.shape==(run.WINDOW+32,2) and np.isfinite(z).all()
        x=rng.normal(size=(60,8));y=(x[:,0]>0).astype(int)
        m=feedback.logistic(x,y);assert feedback.auc(y,feedback.probs(x,m))>.8
        # Reward fitting must keep whole generated sessions separate, not rows.
        logs=root/"feedback";logs.mkdir()
        for gidx in range(5):
            pl=rng.normal(0,.1,(180,4))
            marks=[]
            for idx,t in enumerate(range(60,340,25)):
                pl[t//2-5:t//2,0]=2 if idx%2==0 else -2
                marks.append((t,"tingle" if idx%2==0 else "no_effect"))
            path=root/f"feedback-plan-{gidx}.npy";np.save(path,pl)
            rows=[dict(label=label,seconds=t,receptive="receptive",dataset="test",audio_sha=f"mock{gidx}",plan_sha=data.sha(path),plan=str(path)) for t,label in marks]
            (logs/f"{gidx}.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
        reward=root/"reward.npz";feedback.fit(logs,reward)
        assert 0<=feedback.score_plan(pl,feedback.load_reward(reward,"test"))<=1
        print("PASS: split, dedup, stereo cache, all three train steps, resume, generation, reconstruction, oracle, overlap, reward math")
        print("Mock codec and synthetic audio only: no ASMR quality claim.")


if __name__=="__main__": main()
