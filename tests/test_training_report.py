import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from training_report import history, thin

class ReportTests(unittest.TestCase):
    def test_numeric_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"metrics.jsonl"
            p.write_text('{"step":1,"loss":0.5,"source":"/home/secret","val":NaN}\n{"step":2,"val":0.4}\n{"step":')
            self.assertEqual(history(p),[{"step":1,"loss":.5},{"step":2,"val":.4}])
        self.assertEqual(thin(list(range(1000)),3),[0,500,999])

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
