"""Small synthetic native multirate flow regressions, not perceptual evidence."""
import unittest
import torch
from native_multirate_flow import NativeFlow

class TestNativeFlow(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(1)
        self.model=NativeFlow(slow_dim=8,fast_dim=4,factor=4,slow_width=32,fast_width=32,layers=1)
    def test_loss_and_gradients(self):
        x=torch.randn(2,8,24)
        opt=torch.optim.AdamW(self.model.parameters())
        for _ in range(3):
            opt.zero_grad()
            s,f=self.model.loss(x)
            (s+f).backward();opt.step()
        self.assertTrue(torch.isfinite(s+f))
        self.assertGreater(float(self.model.slow.output.weight.abs().sum()),0)
        self.assertGreater(float(self.model.fast.output.weight.abs().sum()),0)
        self.assertIsNotNone(self.model.fast.guide.weight.grad)
        self.assertIsNotNone(self.model.fast.local.weight.grad)
    def test_oracle_and_prefix(self):
        x=torch.randn(8,24)
        z=self.model.sample(8,2,10,"cpu",slow_guide=x[:,:8])
        torch.testing.assert_close(z[:,:8],x[:,:8],rtol=0,atol=0)
        z=self.model.sample(8,2,10,"cpu",prefix=x[:3])
        torch.testing.assert_close(z[:3],x[:3],rtol=0,atol=0)
        self.assertEqual(self.model.session(8,17,3,2,10,"cpu").shape,(17,24))
        self.assertTrue(torch.isfinite(z).all())
    def test_rank_guard(self):
        with self.assertRaises(ValueError):NativeFlow(slow_dim=8,fast_dim=16,factor=16,slow_width=32,fast_width=32,layers=1)

if __name__=="__main__":unittest.main()
