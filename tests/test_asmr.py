import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from asmr import DIM, HOP, SR, Prior, Windows, frames, flow_loss, sample, split_entries, stats


class CoreTests(unittest.TestCase):
    def test_time_and_split(self):
        self.assertEqual(frames(60), 646)
        rows = [dict(source=str(i), frames=700) for i in range(4) for _ in range(2)]
        tr, va = split_entries(rows, frames(60), 42)
        self.assertTrue(tr and va)
        self.assertFalse({r["source"] for r in tr} & {r["source"] for r in va})

    def test_cache_stats_and_window(self):
        with tempfile.TemporaryDirectory() as d:
            x = np.arange(DIM*32,dtype=np.float32).reshape(DIM,32)
            np.save(Path(d)/"a.npy",x)
            rows = [dict(file="a.npy",frames=32)]
            m,s = stats(d,rows)
            np.testing.assert_allclose(m.numpy(),x.mean(axis=1))
            np.testing.assert_allclose(s.numpy(),x.std(axis=1),rtol=1e-5)
            w = Windows(d,rows,8,0).batch(2)
            self.assertEqual(w.shape,(2,8,DIM))
            self.assertTrue(torch.all(w[:,1:]-w[:,:-1]==1))

    def test_prior_and_sampler(self):
        torch.manual_seed(1)
        model = Prior(32,1)
        opt = torch.optim.AdamW(model.parameters())
        x = torch.randn(2,16,DIM)
        loss = flow_loss(model,x)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        opt.step()
        model.eval()
        a = sample(model,16,2,7,"cpu")
        b = sample(model,16,2,7,"cpu")
        self.assertEqual(a.shape,(16,DIM))
        self.assertTrue(torch.isfinite(a).all())
        torch.testing.assert_close(a,b)


if __name__ == "__main__":
    unittest.main()
