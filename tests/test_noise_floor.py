import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf

from noise_floor import SR, make_reel, rank_windows


class NoiseFloorTests(unittest.TestCase):
    def test_reel_preserves_samples_and_source_diversity(self):
        rng=np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"pcm48";root.mkdir()
            entries=[]
            expected=[]
            for i in range(2):
                a=rng.normal(0,.03,(2,18*SR)).astype(np.float32)
                a[:,0:6*SR]=0  # digital silence is not noise
                a[:,6*SR:12*SR]*=.01
                a[0,9*SR]+=0.0001
                expected.append(a[:,6*SR:12*SR].T.copy())
                filename=f"{i}.npy"
                np.save(root/filename,a)
                entries.append(dict(source=f"source-{i}.opus",file=filename,offset_samples=0))
            (root/"manifest.json").write_text(json.dumps(dict(kind="pcm-v1",sample_rate=SR,entries=entries)))
            out=Path(d)/"review.wav"
            rows=make_reel(root,out)
            y,sr=sf.read(out,dtype="float32",always_2d=True)
            self.assertEqual(sr,SR)
            self.assertEqual(len(rows),2)
            self.assertEqual([r["source_start_seconds"] for r in rows],[6.,6.])
            self.assertTrue(np.array_equal(y[:6*SR],expected[0]))
            self.assertTrue(np.all(y[6*SR:10*SR]==0))
            self.assertTrue(np.array_equal(y[10*SR:],expected[1]))
            self.assertTrue(out.with_suffix(".labels.txt").is_file())
            self.assertEqual(rank_windows(np.zeros((2,6*SR),np.float32),6),[])
            with self.assertRaises(ValueError):
                make_reel(root,out)

if __name__=="__main__":
    unittest.main()
