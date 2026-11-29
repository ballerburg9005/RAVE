import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
import soundfile as sf
from asmr import main, Prior, flow_loss, sample, sample_session, audio_chunks, geometry
from codec import Codec, AudioLoss, SpatialLoss
from artifacts import profile, opus_roundtrip, codec_roundtrip
from unittest.mock import patch
from progress import Progress, duration
from monitor import Monitor
from listener import record_event
from previews import choose_clips
from refinement import MultiScaleCritic, refine_update
from prior_utils import EMA, validate_flow, temporal_features, flow_times, validate_history, shuffle_older_prefix

class Tests(unittest.TestCase):
    def test_dit_prior(self):
        from flow_transformer import FlowTransformer
        torch.manual_seed(20)
        m=FlowTransformer(width=32,layers=2,dim=8,patch=4)
        x=torch.randn(4,32,8)
        self.assertTrue(torch.equal(m(x,torch.ones(4)),torch.zeros_like(x)))
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        for _ in range(10):
            opt.zero_grad();loss=flow_loss(m,x);loss.backward();opt.step()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p).all() for p in m.parameters()))
        z=sample(m.eval(),32,3,42,"cpu",x[0,:8],solver="heun")
        self.assertTrue(torch.equal(z[:8],x[0,:8]))
        self.assertTrue(torch.isfinite(z).all())

    def test_checkpoint_retention(self):
        from asmr import retain_checkpoint,save_checkpoint
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"latest.pt";best=Path(d)/"best.pt"
            save_checkpoint(p,dict(step=1))
            retain_checkpoint(p,best)
            save_checkpoint(p,dict(step=2))
            self.assertEqual(torch.load(best,weights_only=True)["step"],1)
            self.assertEqual(torch.load(p,weights_only=True)["step"],2)

    def test_open_ended_training(self):
        from asmr import training_active,codec_schedule
        from hq_codec import HQCodec
        from types import SimpleNamespace
        import time
        a=SimpleNamespace(steps=None,minutes=None,lr=None,lr_warmup_steps=None,lr_decay_steps=None,lr_floor_ratio=None)
        self.assertTrue(training_active(a,10000000,time.monotonic()-10000000,[False]))
        self.assertFalse(training_active(a,1,time.monotonic(),[True]))
        p=Progress(0,None,time.monotonic(),interval=1)
        q=p.report(10,every=5,force=True,now=p.last_time+2)
        self.assertIsNone(q["finish_eta_seconds"])
        self.assertEqual(q["next_step_milestone"],15)
        m=HQCodec(width=4,dim=8,depth=1)
        schedule=codec_schedule(a,m,0,.0001)
        self.assertEqual(schedule["decay"],0)
        self.assertEqual(codec_schedule(a,m,3000,.0001,schedule),schedule)
        a.lr=.00003
        new=codec_schedule(a,m,3000,.0001,schedule)
        self.assertEqual(new["warmup"],0)
        self.assertEqual(new["decay"],0)
        self.assertAlmostEqual(new["base"],.00003)

    def test_schedule(self):
        from asmr import scheduled_lr
        q=dict(start=100,base=.0001,warmup=10,decay=100,floor=.1)
        self.assertLess(scheduled_lr(q,100),q["base"])
        self.assertAlmostEqual(scheduled_lr(q,110),q["base"])
        self.assertAlmostEqual(scheduled_lr(q,210),.00001)
        self.assertEqual(scheduled_lr(q,210),scheduled_lr(q,1000))
    def test_hq_full_width(self):
        from hq_codec import HQCodec,HQAudioLoss
        for sr in (12000,24000,48000):
            m=HQCodec(sr=sr,noise_coherence="complex",loss_profile="physical",signal_path="scaled")
            n=((2*m.valid_margin+sr+m.hop-1)//m.hop)*m.hop
            x=torch.randn(1,2,n)*.02
            opt=torch.optim.AdamW(m.parameters(),lr=.0001)
            lossfn=HQAudioLoss(m)
            self.assertEqual(lossfn.sub_scales,[32*sr//12000,64*sr//12000])
            y,kl=m(x);loss=lossfn(x,y)+.005*kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step()
            count=sum(p.numel() for p in m.parameters())
            print(f"Full HQ model {sr} Hz: {count:,} parameters; crop {n/m.sr:.3f}s; valid margin {m.valid_margin/m.sr:.3f}s; loss {loss.item():.5f}",flush=True)
            self.assertGreater(count,5000000)
            self.assertEqual(x.shape,y.shape)
            del m,opt,loss,y,x

    def test_hq_cli_12k(self):self.hq_cli(12000)
    def test_hq_cli_24k(self):self.hq_cli(24000)
    def test_hq_cli_48k(self):self.hq_cli(48000)

    def hq_cli(self,sr):
        def run(*args):
            with patch("sys.argv",["asmr.py",*map(str,args)]): main()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"source";source.mkdir()
            for i in range(3):
                sf.write(source/f"{i}.wav",np.random.default_rng(i).normal(0,.03,(48000*5,2)),48000,subtype="FLOAT")
            pcm=root/"pcm";lat=root/"lat";c=root/"hq.pt";p=root/"prior.pt";ref=root/"refined.pt"
            run("ingest",source,pcm,"--rate",sr)
            if sr==48000:
                run("capacity-test",pcm,root/"capacity","--width",4,"--dim",8,"--depth",1,"--steps",1,"--seconds",4,"--clips",1,"--device","cpu")
                cap=json.loads((root/"capacity"/"report.json").read_text())
                self.assertEqual([v["step"] for v in cap["snapshots"]],[0,1])
                self.assertEqual(cap["latent_frames_per_second"],46.875)
                run("capacity-test",pcm,root/"capacity","--width",4,"--dim",8,"--depth",1,"--steps",2,"--seconds",4,"--clips",1,"--device","cpu","--resume")
                cap=json.loads((root/"capacity"/"report.json").read_text())
                self.assertEqual([v["step"] for v in cap["snapshots"]],[0,1,2])
                self.assertEqual(torch.load(root/"capacity"/"capacity-state.pt",map_location="cpu",weights_only=True)["step"],2)
            if sr==12000:run("doctor","--architecture","hq","--width",4,"--dim",8,"--depth",1,"--batch",1,"--steps",1,"--crop",4,"--cache",pcm,"--context",1,"--prior-width",32,"--prior-layers",1,"--prior-batch",1,"--phase2","--device","cpu")
            args=["--architecture","hq","--width",4,"--dim",8,"--depth",1,"--seconds",4,"--batch",1,"--audio-clips",1,"--audio-seconds",1.3,"--device","cpu"]
            if sr==48000:args+=["--fidelity"]
            if sr in (12000,48000):
                boot=root/"bootstrap.pt"
                run("train-codec",pcm,boot,*args,"--structure-only","--steps",1)
                run("train-codec",pcm,boot,*args,"--structure-only","--steps",2,"--resume")
                from asmr import load_codec
                self.assertTrue(load_codec(boot,"cpu").structure_only)
                run("train-codec",pcm,c,*args,"--init-from",boot,"--stochastic-warmup-steps",2,"--steps",1)
                self.assertEqual(load_codec(c,"cpu").stochastic_scale,.5)
            else:run("train-codec",pcm,c,*args,"--steps",1)
            first=torch.load(c,map_location="cpu",weights_only=True)
            if sr in (12000,48000):
                self.assertEqual(first["beta_origin"],0)
                self.assertEqual(first["stochastic_warmup"],2)
                self.assertFalse((root/"hq.best.pt").exists())
            else:self.assertTrue((root/"hq.best.pt").exists())
            run("train-codec",pcm,c,*args,"--steps",2,"--resume","--keep-every",2)
            self.assertTrue((root/"hq.best.pt").exists())
            self.assertTrue((root/"hq.step-2.pt").exists())
            self.assertTrue((root/"hq-samples"/"cohort-latest.json").exists())
            final=torch.load(c,map_location="cpu",weights_only=True)
            self.assertEqual(first["lr_schedule"],final["lr_schedule"])
            self.assertEqual(final["step"],2)
            self.assertEqual(final["stochastic_scale"],1.)
            if sr==48000:
                self.assertTrue(final["config"]["fidelity"])
                self.assertEqual(final["config"]["latent_rate_multiplier"],2)
            run("refine-codec",pcm,ref,"--batch",1,"--critic-width",4,"--warmup",0,"--steps",1,"--codec",c,"--audio-clips",1,"--audio-seconds",1.3,"--device","cpu")
            refined=torch.load(ref,map_location="cpu",weights_only=True)
            self.assertTrue(all(torch.equal(v,refined["model"][k]) for k,v in final["model"].items() if k.startswith("encoder.")))
            run("prepare",pcm,lat,"--codec",ref,"--min-seconds",1,"--device","cpu")
            run("train",lat,p,"--width",32,"--layers",1,"--seconds",1,"--batch",1,"--steps",1,"--codec",ref,"--preview-steps",2,"--device","cpu")
            self.assertEqual(torch.load(p,map_location="cpu",weights_only=True)["config"]["architecture"],"dit")
            self.assertEqual(json.loads((lat/"manifest.json").read_text())["codec_architecture"],"hq")
            run("generate",p,root/"generated.wav","--codec",ref,"--steps",2,"--seconds",2,"--device","cpu")
            x,rate=sf.read(root/"generated.wav",always_2d=True)
            self.assertEqual(x.shape,(2*sr,2))
            self.assertEqual(rate,sr)
            self.assertTrue(np.isfinite(x).all())
            run("evaluate",pcm,root/"eval","--codec",ref,"--seconds",1,"--clips",1,"--device","cpu")
            self.assertEqual(json.loads((root/"eval"/"report.json").read_text())["sample_rate"],sr)

    def test_short_event_diagnostics(self):
        from codec_audit import transient_fingerprint
        x=np.random.default_rng(7).normal(0,.03,(12000,2))
        q=transient_fingerprint(x,x*.5,12000)
        self.assertAlmostEqual(q["fullband/2ms"]["peak_gain_db"][0],-6.02,places=1)
        self.assertGreater(q["fullband/2ms"]["peak_count"][0],0)
        self.assertAlmostEqual(q["fullband/2ms"]["energy_error_db"][0],6.02,places=1)

    def test_fidelity_v2_prefer_signal_to_silence(self):
        from hq_codec import HQCodec,HQAudioLoss
        model=HQCodec(sr=48000,width=4,dim=8,depth=1,loss_profile="fidelity-v2")
        lossfn=HQAudioLoss(model)
        t=torch.arange(16384,dtype=torch.float32)/48000
        # Realistic bandwidth-limited quiet signal + faint upper-band detail.
        x=(.03*torch.sin(2*torch.pi*700*t)+.0003*torch.sin(2*torch.pi*9500*t))[None,None].repeat(1,2,1)
        x[:,1]*=.7
        y=(x+.0001*torch.sin(2*torch.pi*18000*t)).detach().requires_grad_()
        loss=lossfn(x,y)
        silent=lossfn(x,torch.zeros_like(x))
        self.assertLess(float(loss.detach()),float(silent))
        self.assertLess(float(lossfn(x,x)),1e-5)
        loss.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(float(y.grad.abs().sum()),0.)
        self.assertGreater(float(lossfn.amplitude_distance(x,torch.zeros_like(x))),0.)
        self.assertLess(float(lossfn.amplitude_distance(x,x)),1e-6)
        # In a near-empty band, a finite leak should no longer generate a
        # disproportionate squared-ratio objective.
        a=torch.zeros(1,1,8,8);b=torch.full_like(a,.001)
        self.assertLess(float(lossfn.robust_spectral_distance(a,b,torch.tensor([[.01]]))),5.)
        self.assertGreater(float(lossfn.robust_spectral_distance(a,b,torch.tensor([[.01]]))),0.)

    def test_native_microtransient_codec(self):
        from hq_codec import HQCodec,HQAudioLoss
        from codec_audit import microtransient_metrics
        torch.manual_seed(52)
        m=HQCodec(sr=48000,width=4,dim=8,depth=1,upsample="transpose",
                  fidelity=True,latent_rate_multiplier=2,signal_path="full",
                  noise_coherence="complex",loss_profile="fidelity-v3",
                  transient_dim=4,transient_stride=64)
        self.assertEqual((m.hop,m.dim,m.base_dim),(1024,72,8))
        x=torch.randn(1,2,m.hop*16)*.001
        pulse=torch.hann_window(14)*.65
        x[0,0,8000:8014]+=pulse
        x[0,1,8050:8064]-=pulse*.7
        loss=HQAudioLoss(m)
        same=sum(loss.microtransient_distance(x,x))
        inverted=sum(loss.microtransient_distance(x,-x))
        smooth=torch.nn.functional.avg_pool1d(x,49,1,24)
        smeared=sum(loss.microtransient_distance(x,smooth))
        self.assertEqual(float(same),0.)
        self.assertGreater(float(inverted),float(same))
        self.assertGreater(float(smeared),float(same))
        y,kl=m(x)
        self.assertEqual(y.shape,x.shape)
        v=loss(x,y)+.005*kl
        v.backward()
        self.assertTrue(torch.isfinite(v))
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertGreater(float(m.encoder.fast[-1].weight.grad.abs().sum()),0.)
        self.assertGreater(float(m.decoder.transient.wave.weight.grad.abs().sum()),0.)
        m.eval()
        with torch.no_grad():
            z=m.encode(x);self.assertEqual(tuple(z.shape),(1,72,16))
            y=m.decode(z,noise=False)
            zz=z.clone();zz[:,m.base_dim:]=0
            self.assertFalse(torch.equal(y,m.decode(zz,noise=False)))
            restored=HQCodec(**m.config).eval();restored.load_state_dict(m.state_dict())
            self.assertTrue(torch.equal(y,restored.decode(z,noise=False)))
            # Packing order is exactly reversible, including within-frame time.
            fast=torch.arange(4*32,dtype=torch.float32).reshape(1,4,32)
            packed=m.encoder.pack(fast)
            unpacked=packed.reshape(1,16,4,2).permute(0,2,3,1).reshape_as(fast)
            self.assertTrue(torch.equal(fast,unpacked))
            # Independent local decoder windows agree away from their edges.
            z=torch.randn(1,m.dim,128)*.1
            full=m.decode(z,noise=False)
            local=m.decode(z[...,16:112],offset=16,noise=False)
            margin=m.valid_margin
            self.assertTrue(torch.allclose(full[...,16*m.hop+margin:112*m.hop-margin],
                local[...,margin:-margin],atol=1e-5,rtol=1e-4))
        a=x[0].T.numpy()
        q=microtransient_metrics(a,a,48000)
        self.assertTrue(all(e["reference_events"]>0 and e["missing_events"]==0 and e["polarity_agreement"]==1 for e in q))
        # Nonempty NumPy peak arrays previously produced np.int64 counts:
        # capacity-test crashed at its very first JSON snapshot and could
        # also have saved a state that weights_only=True cannot reload.
        self.assertTrue(all(type(e["reference_sub_half_ms_events"]) is int and
                            e["reference_sub_half_ms_events"] > 0 for e in q))
        self.assertEqual(json.loads(json.dumps({"snapshots":[{"clips":[{"microtransient":q}]}]}))
                         ["snapshots"][0]["clips"][0]["microtransient"],q)
        quiet=microtransient_metrics(np.zeros_like(a),np.zeros_like(a),48000)
        self.assertTrue(all(type(e["reference_sub_half_ms_events"]) is int and
                            e["reference_sub_half_ms_events"] == 0 for e in quiet))
        json.dumps(quiet)
        inv=microtransient_metrics(a,-a,48000)
        self.assertTrue(all(e["polarity_agreement"]==0 for e in inv))

    def test_fidelity_codec_geometry_and_loss(self):
        from hq_codec import HQCodec,HQAudioLoss,DilatedResidual
        from asmr import codec_config
        from types import SimpleNamespace
        cfg=codec_config(SimpleNamespace(architecture="hq",width=None,dim=None,depth=None,upsample=None,
            noise_coherence="complex",loss_profile=None,signal_path=None,fidelity=True,latent_rate_multiplier=None),48000)
        self.assertEqual((cfg["width"],cfg["dim"],cfg["upsample"],cfg["signal_path"],cfg["latent_rate_multiplier"]),(96,128,"transpose","full",2))
        self.assertEqual(cfg["loss_profile"],"fidelity-v2")
        from refinement import HQCritic
        d=HQCritic(4,12000,True)
        self.assertEqual(len(d(torch.randn(1,2,4096)*.02)),13)
        for sr in (12000,24000,48000):
            for mult in (2,4):
                m=HQCodec(sr=sr,width=4,dim=8,depth=1,upsample="transpose",signal_path="full",
                    fidelity=True,latent_rate_multiplier=mult,loss_profile="fidelity",noise_coherence="complex")
                self.assertAlmostEqual(sr/m.hop,23.4375*mult)
                x=torch.randn(1,2,m.hop*16)*.02
                y,kl=m(x);self.assertEqual(x.shape,y.shape)
                loss=HQAudioLoss(m);v=loss(x,y)+.005*kl
                self.assertTrue(torch.isfinite(v));v.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertIn("attack",loss.last)
                self.assertTrue(all(layer.scale==1. for layer in m.modules() if isinstance(layer,DilatedResidual)))
                m.eval()
                with torch.no_grad():
                    z=m.encode(x);self.assertTrue(torch.equal(m.decode(z),m.decode(z)))
                self.assertEqual(HQCodec(**m.config).hop,m.hop)
        m=HQCodec(width=4,dim=8,depth=1,loss_profile="rave")
        x=torch.randn(1,2,m.hop*8)*.02
        self.assertTrue(torch.isfinite(HQAudioLoss(m)(x,m(x)[0])))

    def test_hq_codec(self):
        from hq_codec import HQCodec,HQAudioLoss,augment_stereo
        for sr in (12000,24000,48000):
            m=HQCodec(sr=sr,width=4,dim=8,depth=1)
            x=torch.randn(2,2,m.hop*4)*.02
            y,kl=m(x)
            self.assertEqual(y.shape,x.shape)
            loss=HQAudioLoss(m)(x,y)+.005*kl
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            m.eval()
            with torch.no_grad():
                z=m.encode(x)
                y=m.decode(z);again=m.decode(z)
                self.assertTrue(torch.equal(y,again))
                self.assertFalse(torch.equal(y,m.decode(z,noise=False)))
            from codec_audit import quick_probe
            self.assertIn("noise_branch",quick_probe(m,x[:1]))
            a,b=augment_stereo(x,x)
            self.assertTrue(torch.equal(a,b))
    def test_hq_critics(self):
        from hq_codec import HQCodec,HQAudioLoss
        from refinement import HQCritic,refine_update
        m=HQCodec(width=4,dim=8,depth=1).eval().requires_grad_(False)
        m.decoder.requires_grad_(True)
        d=HQCritic(4,12000)
        x=torch.randn(1,2,4096)*.03
        self.assertEqual(len(d(x)),11)
        old={k:v.clone() for k,v in m.encoder.state_dict().items()}
        g=torch.optim.AdamW(m.decoder.parameters(),lr=.0001)
        o=torch.optim.AdamW(d.parameters(),lr=.0001)
        loss=HQAudioLoss(m)
        q=refine_update(m,d,x,g,o,loss,.1,1.)
        self.assertTrue(np.isfinite(list(q.values())).all())
        q=refine_update(m,d,x,g,o,loss,.1,1.,True,False)
        self.assertNotIn("discriminator",q)
        self.assertTrue(all(torch.equal(v,m.encoder.state_dict()[k]) for k,v in old.items()))

    def test_hq_block_equivalence(self):
        import asmr
        from hq_codec import HQCodec
        for sr in (12000,24000,48000):
            m=HQCodec(sr=sr,width=4,dim=8,depth=3,noise_coherence="complex",loss_profile="physical").eval()
            asmr.geometry(sr,m.hop,m.dim)
            rng=np.random.default_rng(71)
            x=rng.normal(0,.02,(2,m.hop*180)).astype(np.float32)
            with torch.no_grad():
                z=m.encode(torch.from_numpy(x[None]))[0].numpy()
                y=m.decode(torch.from_numpy(z[None]))[0].T.numpy()
            zb=asmr.encode_blocks(m,x,block_seconds=1)
            yb=asmr.decode_blocks(m,z,block_seconds=1)
            self.assertTrue(np.allclose(z,zb,rtol=2e-4,atol=2e-6),f"encode seam {sr}")
            self.assertTrue(np.allclose(y,yb,rtol=2e-4,atol=2e-6),f"decode seam {sr}")
            with tempfile.TemporaryDirectory() as d:
                np.save(Path(d)/"x.npy",x)
                offset=m.hop*70;length=m.hop*30
                row=dict(source="s",file="x.npy",offset_samples=0,frames=x.shape[-1])
                meta=dict(source="s",file="x.npy",offset_samples=offset)
                clip=x[:,offset:offset+length]
                v=asmr.contextual_preview(m,d,[row],clip,meta)
                # Stochastic excitation uses the local decode time origin;
                # compare deterministic waveform branch separately above.
                self.assertEqual(v.shape,(length,2))
                self.assertTrue(np.isfinite(v).all())

    def test_hq_audit_valid_center(self):
        from hq_codec import HQCodec
        from codec_audit import quick_probe,latent_oracle
        m=HQCodec(width=4,dim=8,depth=1,noise_coherence="complex",loss_profile="physical").eval()
        n=2*m.valid_margin+4*m.hop
        # At least 250 ms valid center.
        n=max(n,2*m.valid_margin+8*m.hop)
        x=torch.randn(1,2,n)*.03
        with torch.no_grad():
            q=quick_probe(m,x)
        self.assertEqual(q["valid_center_samples"],n-2*m.valid_margin)
        self.assertTrue(q["equivariance_noise_disabled"])
        z=latent_oracle(m.requires_grad_(False),x,steps=1)
        self.assertEqual(z["objective_family"],"hq")
        self.assertEqual(z["valid_center_samples"],q["valid_center_samples"])
        self.assertLessEqual(z["best_objective"],z["initial_objective"])

    def test_hq_scaled_signal_path(self):
        from hq_codec import HQCodec,HQAudioLoss
        torch.manual_seed(81)
        m=HQCodec(width=8,dim=16,depth=3,noise_coherence="complex",signal_path="scaled",loss_profile="physical")
        n=2*m.valid_margin+8*m.hop
        x=torch.randn(2,2,n)*.02
        with torch.no_grad():
            z=m.encode(x)
            self.assertGreater(float(z.std(-1).mean()),.001)
            self.assertGreater(float((z[0]-z[1]).square().mean().sqrt()),.001)
        y,kl=m(x,structure_only=True)
        loss=HQAudioLoss(m)(x,y)
        loss.backward()
        grad=sum(float(p.grad.square().sum()) for p in m.encoder.parameters() if p.grad is not None)**.5
        self.assertGreater(grad,1e-4)
        self.assertTrue(all(p.grad is None for p in m.decoder.noise.parameters()))
        self.assertTrue(torch.isfinite(loss))
        with torch.no_grad():
            a,_=m(x,structure_only=True);b,_=m(x,structure_only=True)
            self.assertTrue(torch.equal(a,b))
            from codec_audit import quick_probe
            m.eval();m.structure_only=True
            q=quick_probe(m,x[:1])
            self.assertTrue(q["structure_only"])
            self.assertFalse(q["noise_branch"]["enabled"])
            self.assertEqual(q["noise_branch"]["noise_fraction_of_output_power"],[0.,0.])

    def test_hq_noise_overlap(self):
        from hq_codec import StereoFilteredNoise
        m=StereoFilteredNoise(4,12000,coherence="complex").eval()
        x=torch.randn(1,4,256)
        with torch.no_grad():
            a=m(x,offset=0)
            b=m(x[...,64:192],offset=64)
        self.assertTrue(torch.allclose(a[...,96:160],b[...,32:96],atol=1e-7,rtol=1e-5))

    def test_combined_preview(self):
        import asmr
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            asmr.geometry(12000,512,32)
            clips=[]
            for i,duration in enumerate((3,6,12)):
                audio=np.full((2,asmr.frames(duration)*512),.01*(i+1),np.float32)
                clips.append(("anchors" if i==0 else "rotating",duration,audio,dict(source=str(i))))
            a=SimpleNamespace(seed=42,audit_previews=False)
            class Recorder:
                def __init__(self): self.tracks={}
                def audio(self,tag,x,sr,step): self.tracks[tag]=x
                def audio_pair(self,tag1,x,tag2,y,sr,step):
                    self.audio(tag1,x,sr,step);self.audio(tag2,y,sr,step);return 1.
                def scalars(self,*args,**kwargs): pass
            m=Recorder()
            with patch("asmr.panel_selection",return_value=clips),patch("asmr.encode_blocks",side_effect=lambda ae,x:x),patch("asmr.decode_blocks",side_effect=lambda ae,z:z.T*.5):
                asmr.preview_panel(a,None,[],out,7,m,512)
            x,sr=sf.read(out/"reference.wav",always_2d=True)
            y,_=sf.read(out/"step-7.wav",always_2d=True)
            ref,_=sf.read(out/"step-7.reference.wav",always_2d=True)
            self.assertEqual(x.shape,(258000,2))
            self.assertTrue(np.array_equal(x,ref))
            self.assertTrue(np.allclose(y,x*.5))
            self.assertTrue(np.all(x[36000:39000]==0))
            self.assertEqual(set(m.tracks),{"audio/reference","audio/reconstruction"})
            info=json.loads((out/"preview-latest.json").read_text())
            self.assertEqual([v["combined_start_seconds"] for v in info["clips"]],[0,3.25,9.5])

    def test_pin_previous_panel(self):
        import asmr
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);out=root/"samples";out.mkdir();(out/"panels").mkdir()
            asmr.geometry(12000,512,32)
            x=np.random.default_rng(5).normal(0,.03,(2,160000)).astype(np.float32)
            np.save(root/"sample.npy",x)
            row=dict(source="heldout",file="sample.npy",frames=x.shape[-1],offset_samples=1000)
            clips=[]
            for i,(seconds,start) in enumerate(((3,77),(6,500),(12,900))):
                ref=f"r{i}.wav";n=seconds*12000
                sf.write(out/ref,x[:,start:start+n].T,12000,subtype="FLOAT")
                clips.append(dict(source=row["source"],file=row["file"],offset_samples=1000+start,seconds=seconds,reference=ref))
            (out/"panels"/"step-6000.json").write_text(json.dumps(dict(step=6000,sample_rate=12000,hop=512,clips=clips)))
            a=SimpleNamespace(cache=root,preview_from_step=6000)
            first=asmr.pinned_panel(a,[row],out)
            a.preview_from_step=None
            second=asmr.pinned_panel(a,[row],out)
            self.assertEqual([v[1] for v in first],[3,6,12])
            for i,(u,v) in enumerate(zip(first,second)):
                self.assertTrue(np.array_equal(u[2],v[2]))
                self.assertTrue(np.array_equal(u[2][:,:round(u[1]*12000)].T,sf.read(out/f"r{i}.wav",dtype="float32")[0]))
            self.assertEqual(json.loads((out/"preview-pinned.json").read_text())["step"],6000)

    def test_latent_probe(self):
        from latent_probe import target_features, fit_readout, score
        rng=np.random.default_rng(11)
        x=rng.normal(0,.03,(2,4096))
        names,features=target_features(x,12000,512)
        self.assertEqual(features.shape,(8,len(names)))
        self.assertTrue(np.isfinite(features).all())
        a=rng.normal(size=(500,4));v=rng.normal(size=(100,4))
        y=a@np.array([[1.,2.],[3.,1.],[-1.,.5],[.2,.4]])
        w=v@np.array([[1.,2.],[3.,1.],[-1.,.5],[.2,.4]])
        pred=fit_readout(a,y,v)
        r2,corr,rmse=score(w,pred,y.mean(0))
        self.assertTrue((r2>.99).all())

    def test_interventional_audit(self):
        from codec_audit import quick_probe, latent_oracle, fingerprint
        torch.manual_seed(13)
        m=Codec(width=4,dim=8,depth=1).eval()
        x=torch.randn(1,2,4096)*.03
        before={k:v.clone() for k,v in m.state_dict().items()}
        rng=torch.get_rng_state().clone()
        q=quick_probe(m,x)
        self.assertTrue(np.isfinite(q["pqmf_roundtrip_error_db"]))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        z=latent_oracle(m,x,2)
        self.assertLessEqual(z["best_objective"],z["initial_objective"])
        self.assertTrue(all(torch.equal(v,m.state_dict()[k]) for k,v in before.items()))
        self.assertTrue(all(p.grad is None for p in m.parameters()))
        a=x[0].T.numpy()
        b=fingerprint(a,a,12000,512)
        self.assertLess(abs(b["bands"]["1000-2000Hz"]["energy_gain_db"][0]),1e-6)

    def test_preview_schedule(self):
        from types import SimpleNamespace
        import asmr
        with tempfile.TemporaryDirectory() as d:
            rows=[]
            for i in range(3):
                name=f"{i}.npy"
                np.save(Path(d)/name,np.random.default_rng(i).normal(0,.03,(2,13*12000)).astype(np.float32))
                rows.append(dict(source=name,file=name,frames=13*12000,offset_samples=0))
            a=SimpleNamespace(cache=d,seed=42,audio_seconds=None,audio_clips=None,rotating_clips=None)
            asmr.geometry(12000,512,32)
            x=asmr.panel_selection(a,rows,1,15360)
            y=asmr.panel_selection(a,rows,1000,15360)
            self.assertEqual([v[1] for v in x],[3,6,12])
            self.assertEqual(len({v[3]["source"] for v in x}),3)
            self.assertEqual(x[0][3],y[0][3])
            self.assertEqual([v[3] for v in x],[v[3] for v in y])
            self.assertTrue(all(np.array_equal(u[2],v[2]) for u,v in zip(x,y)))


    def test_counterfactual_events(self):
        from acoustic_diagnostics import event_evidence
        rng=np.random.default_rng(9)
        x=rng.normal(0,.03,(24000,2))
        y=x*.5
        q=event_evidence(x,y,12000)
        c=q["counterfactual"]
        self.assertTrue(np.allclose(c["per_channel_gain"],2))
        self.assertGreater(c["gain_only_improvement_db"],50)
        self.assertEqual(c["common_delay_samples"],0)
        self.assertEqual(len(q["local_event_map"]["reference_band_db"]),40)
        y=np.roll(x,5,axis=0)*.5
        q=event_evidence(x,y,12000)["counterfactual"]
        self.assertEqual(q["common_delay_samples"],5)
        self.assertGreater(q["delay_plus_gain_improvement_db"],50)

    def test_acoustic_diagnostics(self):
        from acoustic_diagnostics import diagnose_pair
        rng=np.random.default_rng(13)
        x=rng.normal(0,.03,(24000,2))
        same=diagnose_pair(x,x,12000,512)["summary"]
        self.assertAlmostEqual(same["envelope_correlation"],1.)
        self.assertAlmostEqual(same["coherence_error"],0.)
        self.assertAlmostEqual(same["excess_grid_modulation_db"],0.)
        y=x.copy();y[:,1]=np.roll(y[:,1],4)
        d=diagnose_pair(x,y,12000,512)
        self.assertEqual(d["lag"][1]["lag_samples"],4)
        self.assertGreater(d["summary"]["coherence_error"],.01)
        y=x*(1+.8*np.cos(2*np.pi*np.arange(len(x))/512))[:,None]
        d=diagnose_pair(x,y,12000,512)
        self.assertGreater(d["summary"]["excess_grid_modulation_db"],3)
        z=diagnose_pair(np.zeros_like(x),np.zeros_like(x),12000,512)
        self.assertTrue(np.isfinite(z["summary"]["coherence_error"]))


    def test_spatial_loss(self):
        from evaluation import audio_metrics
        torch.manual_seed(7)
        l=torch.randn(2,1,4096)*.03
        x=torch.cat([l,.5*l],1)
        y=x.flip(1).clone().requires_grad_()
        f=SpatialLoss(12000)
        same,terms=f(x,x)
        self.assertLess(same.item(),1e-6)
        wrong,terms=f(x,y)
        self.assertGreater(wrong.item(),.1)
        wrong.backward();self.assertTrue(torch.isfinite(y.grad).all())
        inverted=x.clone();inverted[:,1]*=-1
        self.assertGreater(f(x,inverted)[1]["complex_spatial"].item(),.1)
        silent=torch.zeros_like(x,requires_grad=True)
        loss,_=f(x,silent);loss.backward();self.assertTrue(torch.isfinite(silent.grad).all())
        a=x[0].T.numpy();b=y[0].detach().T.numpy()
        self.assertGreater(audio_metrics(a,b,12000)["local_ild_error_db"],5)

    def test_diverse_previews(self):
        with tempfile.TemporaryDirectory() as d:
            rows=[]
            for i in range(3):
                name=f"{i}.npy";x=np.random.default_rng(i).normal(0,.03,(2,4096)).astype(np.float32)
                np.save(Path(d)/name,x)
                rows.append(dict(file=name,source=name,frames=4096,offset_samples=0))
            a=choose_clips(d,rows,1024,3,7);b=choose_clips(d,rows,1024,3,7)
            self.assertEqual(len({m["source"] for _,m in a}),3)
            self.assertEqual([m for _,m in a],[m for _,m in b])
            self.assertTrue(all(np.array_equal(x,y) for (x,_),(y,_) in zip(a,b)))
    def test_refine_frozen_encoder(self):
        torch.manual_seed(42)
        m=Codec(width=4,dim=8,depth=1).eval().requires_grad_(False)
        m.decoder.requires_grad_(True)
        d=MultiScaleCritic(width=4)
        x=torch.randn(2,2,4096)*.03
        before={k:v.clone() for k,v in m.encoder.state_dict().items()}
        decoder_before=[p.clone() for p in m.decoder.parameters()]
        g=torch.optim.AdamW(m.decoder.parameters(),lr=.001)
        o=torch.optim.AdamW(d.parameters(),lr=.001)
        stats=refine_update(m,d,x,g,o,AudioLoss(12000),.1,1.)
        self.assertTrue(np.isfinite(list(stats.values())).all())
        self.assertTrue(all(torch.equal(v,m.encoder.state_dict()[k]) for k,v in before.items()))
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(decoder_before,m.decoder.parameters())))

    def test_higher_rate_codec_shapes(self):
        for sr in (24000,48000):
            m=Codec(sr=sr,width=4,dim=8,depth=1)
            x=torch.randn(1,2,m.hop*4)*.03
            y,k=m(x)
            self.assertEqual(y.shape,x.shape)
            loss=AudioLoss(sr)(x,y)+.0001*k
            self.assertTrue(torch.isfinite(loss));loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_prior_ema_and_validation(self):
        torch.manual_seed(7)
        m=Prior(32,1,8,4,conditional=True)
        ema=EMA(m,.9)
        original=next(ema.model.parameters()).clone()
        with torch.no_grad(): next(m.parameters()).add_(1.)
        ema.update(m,100)
        self.assertTrue(torch.allclose(next(ema.model.parameters()),original+.1,atol=1e-6))
        x=torch.randn(4,32,8)
        a=validate_flow(ema.model,x,7);b=validate_flow(ema.model,x,7)
        self.assertEqual(a,b)
        self.assertIn("prefix_gain/t0.90",a)
        self.assertTrue(np.isfinite(list(a.values())).all())
        self.assertIn("correlation_0.1s",temporal_features(x,23.4375))
        z=sample(ema.model,32,3,42,"cpu",x[0,:8],solver="heun")
        self.assertTrue(torch.equal(z[:8],x[0,:8]))
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue(((flow_times(100,"cpu",distribution="logit-normal")>=0)&(flow_times(100,"cpu",distribution="logit-normal")<=1)).all())

    def test_controlled_history(self):
        # Synthetic sequence: local-only predictor cannot benefit from shuffling
        # older history; an order-sensitive predictor demonstrably can respond.
        x=torch.arange(2*128*2,dtype=torch.float32).reshape(2,128,2)/256
        prefix=x[:,:64]
        shuffled=shuffle_older_prefix(prefix,4,4.,seed=7)
        self.assertTrue(torch.equal(shuffled[:,-8:],prefix[:,-8:]))
        self.assertTrue(torch.equal(shuffled.sort(dim=1).values,prefix.sort(dim=1).values))
        self.assertFalse(torch.equal(shuffled,prefix))
        self.assertTrue(torch.equal(shuffled,shuffle_older_prefix(prefix,4,4.,seed=7)))
        self.assertIsNone(shuffle_older_prefix(prefix[:,:8],4,4.))
        class Local(torch.nn.Module):
            patch=4
            conditional=True
            def forward(self,x,t,known):
                last=int(known[0].sum())-1
                return x[:,last:last+1].expand_as(x)
        class Older(Local):
            def forward(self,x,t,known):
                return x[:,:1].expand_as(x)
        local=validate_history(Local(),x,4.,seed=7)
        older=validate_history(Older(),x,4.,seed=7)
        self.assertIn("gain/keep2s/5-15s/t1.00",local)
        self.assertTrue(all(v==0 for k,values in local.items() if k.startswith("gain/") for v in values))
        self.assertTrue(any(abs(v)>1e-6 for k,values in older.items() if k.startswith("gain/") for v in values))
        self.assertEqual(local,validate_history(Local(),x,4.,seed=7))

    def test_prior_learns_simple_distribution(self):
        torch.manual_seed(123)
        m=Prior(32,1,4,2,conditional=True)
        opt=torch.optim.AdamW(m.parameters(),lr=.002)
        # Independent noise, same deliberately simple smooth latent process.
        t=torch.linspace(0,2*torch.pi,16)[None,:,None]
        x=torch.sin(t+torch.arange(4)[None,None,:]).expand(8,-1,-1).contiguous()
        initial=validate_flow(m.eval(),x,77)["unconditional/t0.90"]
        m.train()
        for _ in range(120):
            opt.zero_grad();loss=flow_loss(m,x);loss.backward();opt.step()
        after=validate_flow(m.eval(),x,77)["unconditional/t0.90"]
        self.assertLess(after,initial*.7)

    def test_ffmpeg_early_close(self):
        # Reproduce reconstruction / capped ingestion: read just one short
        # chunk from a file much bigger than the stdout pipe buffer.
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"long.wav"
            sf.write(path,np.zeros((12000*20,2),np.float32),12000,subtype="FLOAT")
            geometry(12000,512,32)
            chunks=audio_chunks(path,512)
            x,_=next(chunks)
            self.assertEqual(x.shape,(2,512))
            chunks.close()

    def test_listener_events(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"session.jsonl"
            info=dict(seconds=20,sample_rate=12000,hop=512,seed=7)
            row=record_event(path,info,"test",dict(event="tingle",position=2,score=3,playing=True))
            self.assertEqual(row["latent_frame"],46)
            row=record_event(path,info,"test",dict(event="state_on",position=3,playing=True))
            self.assertIsNone(row["score"])
            self.assertEqual(len(path.read_text().splitlines()),2)
            with self.assertRaises(ValueError): record_event(path,info,"test",dict(event="tingle",position=22,score=1,playing=True))

    def test_tensorboard_stereo(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"run.pt"
            m=Monitor(path)
            m.scalars(3,**{"train/loss":.5})
            m.audio("audio/reference",np.zeros((240,2),np.float32),12000,3)
            m.close()
            e=EventAccumulator(str(Path(d)/"tensorboard"/"run")).Reload()
            self.assertEqual(e.Scalars("train/loss")[0].value,.5)
            import io
            x,sr=sf.read(io.BytesIO(e.Audio("audio/reference")[0].encoded_audio_string),always_2d=True)
            self.assertEqual((x.shape,sr),((960,2),48000))
            self.assertLess(float(np.max(np.abs(x))),1e-4)
            from training_report import tb_scalars
            self.assertEqual(tb_scalars(Path(d)/"tensorboard"/"run")["train/loss"],[[3,.5]])
            # A large audio record must not prevent the following scalar
            # from being read, and resumed events purge obsolete steps.
            m=Monitor(path,resume_step=3)
            m.audio("audio/generated",np.zeros((12000,2),np.float32),12000,4)
            m.scalars(4,**{"train/loss":.25})
            m.scalars(5,**{"train/loss":.125})
            m.close()
            m=Monitor(path,resume_step=4)
            m.scalars(5,**{"train/loss":.0625})
            m.close()
            self.assertEqual(tb_scalars(Path(d)/"tensorboard"/"run")["train/loss"],[[3,.5],[4,.25],[5,.0625]])

    def test_eta(self):
        with patch("progress.time.monotonic",return_value=100):
            p=Progress(200,10000,100,minutes=1,interval=10)
        self.assertIsNone(p.report(210,now=101))
        d=p.report(400,every=1000,last_save=100,now=110)
        self.assertEqual(d["steps_per_second"],20)
        self.assertEqual(d["finish_eta_seconds"],50)
        self.assertEqual(d["projected_final_step"],1400)
        self.assertEqual(d["next_preview_eta_seconds"],30)
        self.assertEqual(duration(3661),"01:01:01")

    def test_codec(self):
        m=Codec(width=4,dim=8,depth=1)
        x=torch.randn(2,2,4096)*.1
        z=m.encode(x)
        self.assertEqual(z.shape,(2,8,8))
        y,k=m(x)
        self.assertEqual(y.shape,x.shape)
        loss=AudioLoss(12000)(x,y)+.0001*k
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        q=m.pqmf.inverse(m.pqmf(x))
        self.assertEqual(q.shape,x.shape)
        err=(q[...,512:-512]-x[...,512:-512]).square().mean()/x[...,512:-512].square().mean()
        self.assertLess(err.item(),.03)
    def test_artifact_tools(self):
        sr=12000
        n=np.arange(sr*2)/sr
        x=np.stack([.1*np.sin(2*np.pi*1000*n),.05*np.sin(2*np.pi*1000*n+.4)]).astype(np.float32)
        q=profile(x,sr)
        self.assertTrue(900<q["rolloff99_hz"]<1100)
        self.assertAlmostEqual(q["level_difference_db"],6.02,places=1)
        y=opus_roundtrip(x,sr,48)
        self.assertEqual(y.shape,x.shape)
        self.assertTrue(np.isfinite(y).all())
        from scipy.signal import correlate
        x=np.random.default_rng(7).normal(0,.1,(2,sr*2)).astype(np.float32)
        y=opus_roundtrip(x,sr,96)
        c=correlate(y[0],x[0],mode="full")
        self.assertLessEqual(abs(np.argmax(c)-(x.shape[-1]-1)),1)
    def test_mp3_aac_alignment(self):
        from scipy.signal import correlate
        for sr in (12000,24000,48000):
            x=np.random.default_rng(7).normal(0,.1,(2,sr+17)).astype(np.float32)
            for codec in ("mp3","aac"):
                y=codec_roundtrip(x,sr,96,codec)
                self.assertEqual(y.shape,x.shape)
                self.assertTrue(np.isfinite(y).all())
                for ch in range(2):
                    lag=np.argmax(correlate(y[ch],x[ch],mode="full"))-(x.shape[-1]-1)
                    self.assertLessEqual(abs(lag),1)

    def test_conditional_prior(self):
        m=Prior(32,1,8,4,conditional=True)
        x=torch.randn(2,16,8)
        loss=flow_loss(m,x);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        prefix=x[0,:4]
        y=sample(m.eval(),16,2,1,'cpu',prefix)
        self.assertTrue(torch.equal(y[:4],prefix))
        z=sample_session(m,16,40,4,2,1,'cpu')
        self.assertEqual(z.shape,(40,8))
        self.assertTrue(torch.isfinite(z).all())

    def test_prior(self):
        m=Prior(32,1,8,4)
        x=torch.randn(2,16,8)
        loss=flow_loss(m,x);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        y=sample(m.eval(),16,2,1,"cpu")
        self.assertEqual(y.shape,(16,8))
        self.assertTrue(torch.isfinite(y).all())
    def test_full_cli(self):
        def run(*args):
            with patch("sys.argv",["asmr.py",*map(str,args)]): main()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);source=root/"source";source.mkdir()
            for i in range(3):
                rng=np.random.default_rng(i)
                sf.write(source/f"{i}.wav",rng.normal(0,.03,(24000,2)),12000,subtype="FLOAT")
            pcm=root/"pcm";lat=root/"lat";c=root/"codec.pt";p=root/"prior.pt"
            run("doctor","--device","cpu","--width",4,"--dim",8,"--depth",1,"--batch",2,"--crop",.35,"--context",1,"--prior-width",32,"--prior-layers",1,"--prior-batch",2,"--steps",1)
            run("ingest",source,pcm,"--max-file-minutes",.03)
            run("analyze",pcm,root/"profile.json")
            self.assertTrue((root/"profile.json").exists())
            run("degrade",pcm,root/"degraded","--bitrates",48)
            run("train-codec",pcm,c,"--width",4,"--dim",8,"--depth",1,"--seconds",.35,"--batch",2,"--steps",1,"--degraded",root/"degraded","--degrade-prob",1,"--device","cpu")
            run("train-codec",pcm,c,"--width",4,"--dim",8,"--depth",1,"--seconds",.35,"--batch",2,"--steps",2,"--resume","--degraded",root/"degraded","--degrade-prob",1,"--device","cpu")
            fork=root/"spatial.pt"
            run("train-codec",pcm,fork,"--init-from",c,"--width",4,"--dim",8,"--depth",1,"--seconds",.35,"--batch",2,"--steps",1,"--spatial-weight",.25,"--audio-clips",1,"--device","cpu")
            ck=torch.load(fork,map_location="cpu",weights_only=True)
            self.assertEqual(ck["init_step"],2);self.assertEqual(ck["step"],1)
            run("train-codec",pcm,fork,"--width",4,"--dim",8,"--depth",1,"--seconds",.35,"--batch",2,"--steps",2,"--spatial-weight",.25,"--audio-clips",1,"--resume","--lr",.00003,"--device","cpu")
            saved=torch.load(fork,map_location="cpu",weights_only=True)
            self.assertAlmostEqual(saved["optimizer"]["param_groups"][0]["lr"],.00003)
            original_bytes=fork.read_bytes()
            run("compare-codec-lr",pcm,root/"lr-test","--codec",fork,"--rates",.0001,.00003,"--steps",2,"--per-source",1,"--device","cpu")
            report=json.loads((root/"lr-test"/"report.json").read_text())
            self.assertEqual(len(report["candidates"]),2)
            self.assertEqual(fork.read_bytes(),original_bytes)
            refined=root/"refined.pt"
            run("refine-codec",pcm,refined,"--codec",c,"--seconds",.35,"--batch",2,"--critic-width",4,"--warmup",0,"--steps",1,"--audio-clips",1,"--audio-seconds",.35,"--device","cpu")
            run("refine-codec",pcm,refined,"--codec",c,"--seconds",.35,"--batch",2,"--critic-width",4,"--warmup",0,"--steps",2,"--audio-clips",1,"--audio-seconds",.35,"--device","cpu","--resume")
            original=torch.load(c,map_location="cpu",weights_only=True)["model"]; refined_model=torch.load(refined,map_location="cpu",weights_only=True)["model"]
            self.assertTrue(all(torch.equal(v,refined_model[k]) for k,v in original.items() if k.startswith("encoder.")))
            run("reconstruct",source/"0.wav",root/"recon.wav","--codec",c,"--seconds",1,"--device","cpu")
            run("prepare",pcm,lat,"--codec",c,"--min-seconds",1,"--device","cpu")
            run("prepare",pcm,lat,"--codec",c,"--min-seconds",1,"--resume","--device","cpu")
            run("inspect-latents",lat,root/"latent-report.json")
            run("evaluate",pcm,root/"eval","--codec",c,"--seconds",1,"--clips",1,"--device","cpu")
            run("probe-codec",pcm,root/"readout","--codec",c,"--seconds",.35,"--per-source",1,"--device","cpu")
            self.assertIn("feature_readout",json.loads((root/"readout"/"report.json").read_text()))
            run("audit-codec",pcm,root/"audit","--codec",c,"--seconds",.35,"--clips",1,"--oracle-steps",2,"--device","cpu")
            self.assertIn("oracle",json.loads((root/"audit"/"report.json").read_text())["clips"]["clip_01"])
            run("train",lat,p,"--width",32,"--layers",1,"--seconds",1,"--batch",2,"--steps",1,"--codec",c,"--preview-steps",2,"--device","cpu")
            self.assertTrue((root/"prior-samples"/"step-1.wav").exists())
            run("train",lat,p,"--width",32,"--layers",1,"--seconds",1,"--batch",2,"--steps",2,"--resume","--device","cpu")
            run("evaluate-prior",lat,p,root/"prior-eval","--codec",c,"--clips",1,"--steps",2,"--device","cpu")
            self.assertTrue((root/"prior-eval"/"report.json").exists())
            run("generate",p,root/"out.wav","--codec",c,"--steps",2,"--device","cpu")
            audio,sr=sf.read(root/"out.wav")
            self.assertEqual(sr,12000)
            self.assertEqual(audio.shape,(24*512,2))
            self.assertTrue(np.isfinite(audio).all())
            run("mark",root/"out.wav",.5)
            self.assertTrue((root/"out.feedback.jsonl").exists())


    def test_predictive_gesture_tokenizer(self):
        from gesture_tokenizer import GestureTokenizer
        torch.manual_seed(41)
        m=GestureTokenizer(block=8,dim=8,rank=4,width=64,layers=2,horizons=[1,2,4])
        with torch.no_grad():m.target_basis.copy_(torch.linalg.qr(torch.randn(64,4)).Q)
        x=torch.randn(2,80,8)
        changed=x.clone();changed[:,40:]+=10
        self.assertTrue(torch.allclose(m.encode(x)[:,:5],m.encode(changed)[:,:5],atol=1e-6))
        c=m.encode(x)
        self.assertEqual(tuple(c.shape),(2,10,4))
        self.assertEqual(tuple(m.guide(c).shape),tuple(x.shape))
        loss,terms=m.objective(x,.5)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertGreater(float(m.predict[0].weight.grad.abs().sum()),0.)
        self.assertGreater(float(m.pool[-1].weight.grad.abs().sum()),0.)

    def test_causal_event_planner(self):
        from autoregressive_prior import Planner,render_detail,ContiguousWindows
        from hierarchical_prior import Hierarchy
        torch.manual_seed(123)
        m=Planner(rank=4,width=64,layers=2,horizons=[1,3,5],forecast=True)
        x=torch.randn(2,12,4)
        changed=x.clone();changed[:,6:]+=10
        # The state predicting token six must not see token six or later.
        self.assertTrue(torch.allclose(m.states(x[:,:-1])[:,:7],m.states(changed[:,:-1])[:,:7],atol=2e-6))
        loss,future=m.loss(x)
        (loss+future).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        self.assertTrue(torch.isfinite(m.forecast.weight.grad).all())
        opt=torch.optim.AdamW(m.parameters(),lr=.001)
        opt.step();opt.zero_grad(set_to_none=True)
        loss,future=m.loss(x);(loss+future).backward()
        self.assertGreater(float(m.forecast.weight.grad.abs().sum()),0.)
        r=m.eval().history_test(x,3,42)
        self.assertEqual(len(r),3)
        self.assertTrue(all(np.isfinite(r)))
        p=m.eval().plan(11,6,2,42,"cpu")
        self.assertEqual(tuple(p.shape),(11,4))
        self.assertTrue(torch.equal(p,m.plan(11,6,2,42,"cpu")))
        h=Hierarchy(dict(block=8,dim=8,rank=4,width=32,layers=1)).eval()
        with torch.no_grad():h.basis.copy_(torch.linalg.qr(torch.randn(64,4)).Q)
        z=render_detail(h,p,6,2,2,11)
        self.assertEqual(tuple(z.shape),(88,8))
        self.assertTrue(torch.isfinite(z).all())
        self.assertTrue(torch.allclose(h.split(z[None])[0][0],p,atol=2e-5))
        with tempfile.TemporaryDirectory() as d:
            rows=[]
            for i,start in enumerate((0,17,80)):
                np.save(Path(d)/f"{i}.npy",np.full((2,4),i,dtype=np.float16))
                rows.append(dict(source="one",offset_samples=start,frames=4,file=f"{i}.npy"))
            sampler=ContiguousWindows(d,rows,6,42,4)
            self.assertEqual(len(sampler.segments),1)
            crop=sampler.window(sampler.segments[0],1)
            self.assertEqual(crop[:,0].tolist(),[0.,0.,0.,1.,1.,1.])

    def test_hierarchical_projection_and_flow(self):
        from hierarchical_prior import Hierarchy
        torch.manual_seed(17)
        model=Hierarchy(dict(block=8,dim=8,rank=4,width=32,layers=1))
        with torch.no_grad():
            basis=torch.linalg.qr(torch.randn(64,4)).Q
            model.basis.copy_(basis)
            model.center.copy_(torch.randn(64)*.1)
            model.scale.copy_(torch.rand(4)+.5)
        x=torch.randn(2,32,8)
        c,r=model.split(x)
        self.assertTrue(torch.allclose(model.guide(c)+r,x,atol=2e-5))
        self.assertLess(float((model.flatten(r)@model.basis).abs().max()),2e-5)
        a,b=model.loss(x)
        (a+b).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        prefix=x[0,:8]
        y=model.eval().sample(32,2,42,"cpu",prefix)
        self.assertTrue(torch.equal(y[:8],prefix))
        z=model.session(32,64,8,2,42,"cpu")
        self.assertEqual(tuple(z.shape),(64,8))
        self.assertTrue(torch.isfinite(z).all())
        from prior_utils import EMA
        ema=EMA(model)
        ema.update(model,1)
        self.assertTrue(torch.equal(ema.model.basis,model.basis))

if __name__=="__main__": unittest.main()
