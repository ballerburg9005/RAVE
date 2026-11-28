import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from training_report import history, thin, audio_snapshot, push_tree, corpus_summary

class ReportTests(unittest.TestCase):
    def test_numeric_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"metrics.jsonl"
            p.write_text('{"step":1,"loss":0.5,"source":"/home/secret","val":NaN}\n{"step":2,"val":0.4}\n{"step":')
            self.assertEqual(history(p),[{"step":1,"loss":.5},{"step":2,"val":.4}])
        self.assertEqual(thin(list(range(1000)),3),[0,500,999])

    def test_corpus_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/"pcm12";p.mkdir()
            (p/"manifest.json").write_text(json.dumps(dict(kind="pcm-v1",sample_rate=12000,entries=[dict(source="private",frames=12000,profile=dict(rms_dbfs=-30))])))
            result=corpus_summary(root)["pcm12"]
            self.assertEqual(result["recordings"],1)
            self.assertEqual(result["metrics"]["rms_dbfs"]["median"],-30)
            self.assertNotIn("private",json.dumps(result))

    def test_audio_snapshot(self):
        import numpy as np
        import soundfile as sf
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for i in range(3):
                p=root/"runs"/"demo-samples"/"diverse"/f"clip-{i+1:02d}"
                p.mkdir(parents=True)
                x=np.random.default_rng(i).normal(0,.03,(12000,2)).astype(np.float32)
                sf.write(p/"reference.wav",x,12000,subtype="FLOAT")
                sf.write(p/"step-2.wav",x,12000,subtype="FLOAT")
            files,details=audio_snapshot(root)
            self.assertEqual(len(files),6)
            self.assertEqual(len(details),3)
            self.assertTrue(all(d["step"]==2 for d in details))
            self.assertLess(sum(map(len,files.values())),16*1024*1024)
            # All three durations fit at native 48kHz without downsampling.
            for i in range(3):
                p=root/"runs"/"demo-samples"/"diverse"/f"clip-{i+1:02d}"
                x=np.random.default_rng(i).normal(0,.03,(48000*12,2)).astype(np.float32)
                sf.write(p/"reference.wav",x,48000,subtype="FLOAT")
                sf.write(p/"step-2.wav",x,48000,subtype="FLOAT")
            files,details=audio_snapshot(root)
            self.assertEqual(len(files),6)
            self.assertLess(sum(map(len,files.values())),16*1024*1024)
            self.assertEqual([d["uploaded_seconds"] for d in details],[3,6,12])

    def test_real_git_push(self):
        script=Path(__file__).resolve().parents[1]/"training_report.py"
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);local=root/"local";remote=root/"remote.git";local.mkdir()
            def g(*args):
                return subprocess.check_output(["git",*args],cwd=local,stderr=subprocess.STDOUT).decode()
            g("init","-b","master");g("config","user.name","CI");g("config","user.email","ci@example.invalid")
            g("init","--bare",str(remote));g("remote","add","origin",str(remote))
            (local/"training_report.py").write_bytes(script.read_bytes())
            g("add","training_report.py");g("commit","-m","initial")
            runs=local/"runs";runs.mkdir()
            (runs/"demo.metrics.jsonl").write_text('{"step":1,"recon":0.5,"source":"private filename"}\n')
            subprocess.run([sys.executable,"training_report.py","--install"],cwd=local,check=True)
            g("push","-u","origin","master")
            first=json.loads(g("--git-dir",str(remote),"show","training-report:report.json"))
            self.assertEqual(first["runs"]["demo"]["history"],[{"step":1,"recon":.5}])
            (runs/"demo.metrics.jsonl").write_text('{"step":2,"recon":0.2}\n')
            g("push")  # no new code commits
            second=json.loads(g("--git-dir",str(remote),"show","training-report:report.json"))
            self.assertEqual(second["runs"]["demo"]["history"][0]["step"],2)
            self.assertEqual(g("--git-dir",str(remote),"rev-list","--count","master").strip(),"1")
