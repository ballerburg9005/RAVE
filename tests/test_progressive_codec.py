"""Regression tests for the progressive codec, independent of real data."""
import unittest
import torch
from progressive_codec import ProgressiveCodec,FeatureCorrection,scheduled_lr,perturb,phase_distance

class TestProgressiveCodec(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.core=ProgressiveCodec(width=8,dim=4)
        self.x=torch.randn(1,2,2048)*.05

    def test_multiday_schedule(self):
        peak=1e-4;horizon=500000
        self.assertAlmostEqual(scheduled_lr(0,peak,horizon),peak*.01)
        self.assertAlmostEqual(scheduled_lr(2000,peak,horizon),peak)
        self.assertAlmostEqual(scheduled_lr(125000,peak,horizon),peak)
        self.assertAlmostEqual(scheduled_lr(horizon,peak,horizon),peak*.2)
        self.assertAlmostEqual(scheduled_lr(horizon+12345,peak,horizon),peak*.2)
        self.assertGreater(scheduled_lr(200000,peak,horizon),scheduled_lr(400000,peak,horizon))

    def test_relative_noise_scale_equivariance(self):
        z=torch.randn(2,4,64)
        a=perturb(z,.08,torch.Generator().manual_seed(1),relative=True)
        b=perturb(z*10,.08,torch.Generator().manual_seed(1),relative=True)
        torch.testing.assert_close(a,b/10)
        self.assertTrue(torch.isfinite(perturb(torch.zeros_like(z),.08,relative=True)).all())

    def test_phase_objective(self):
        class Identity:
            def crop(self,x):return x
        self.assertEqual(float(phase_distance(self.x,self.x,Identity())),0.)
        self.assertGreater(float(phase_distance(self.x,self.x.roll(1,-1),Identity())),0.)

    def test_standalone(self):
        z=self.core.encode(self.x)
        self.assertEqual(z.shape,(1,4,4))
        y=self.core.decode(z)
        self.assertEqual(y.shape,self.x.shape)
        loss=(y-self.x).square().mean();loss.backward()
        self.assertTrue(torch.isfinite(y).all())
        self.assertIsNotNone(self.core.encoder[0].parametrizations.weight.original0.grad)

    def test_frozen_core_and_zero_identity(self):
        ae=ProgressiveCodec(width=8,dim=4,transient_dim=2)
        ae.import_core(self.core.state_dict())
        slow=self.core.encode(self.x).detach()
        reference=self.core.decode(slow).detach()
        torch.testing.assert_close(ae.decode_base(slow),reference,rtol=0,atol=0)
        z=ae.encode(self.x)
        self.assertEqual(z.shape,(1,20,4))
        fast=ae.unpack_fast(z[:,4:])
        torch.testing.assert_close(ae.pack_fast(fast),z[:,4:],rtol=0,atol=0)
        zero=torch.cat((slow,torch.zeros_like(z[:,4:])),1)
        torch.testing.assert_close(ae.decode(zero),reference,rtol=0,atol=0)
        opt=torch.optim.AdamW([p for p in ae.parameters() if p.requires_grad],lr=.001)
        for _ in range(3):
            opt.zero_grad()
            y=ae.decode(ae.encode(self.x))
            (y-self.x).square().mean().backward();opt.step()
        self.assertIsNotNone(ae.corrections[0].map.weight.grad)
        self.assertGreater(float(ae.corrections[0].map.weight.abs().sum()),0)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(ae.decode_base(slow),reference,rtol=0,atol=0)
        torch.testing.assert_close(ae.decode(zero),reference,rtol=0,atol=0)
        for k,v in self.core.state_dict().items():
            torch.testing.assert_close(ae.state_dict()[k],v,rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for p in ae.encoder.parameters()))

    def test_native_feature_rates(self):
        fast=torch.randn(1,2,32)
        for r in (1,2,4,8,32):
            m=FeatureCorrection(2,5,8,r)
            h=torch.randn(1,5,4*r)
            torch.testing.assert_close(m(h,fast),h,rtol=0,atol=0)
            with torch.no_grad():m.map.weight.normal_(std=.01)
            torch.testing.assert_close(m(h,torch.zeros_like(fast)),h,rtol=0,atol=0)
            self.assertFalse(torch.equal(m(h,fast),h))

    def test_adversarial_base_update(self):
        from refinement import MultiScaleCritic, refine_update
        ae=self.core
        ae.requires_grad_(False)
        for m in (ae.stem,ae.stages,ae.wave):m.requires_grad_(True)
        before={k:v.detach().clone() for k,v in ae.encoder.state_dict().items()}
        wave=ae.wave.parametrizations.weight.original0.detach().clone()
        critic=MultiScaleCritic(width=4,scales=1)
        g=torch.optim.AdamW([p for p in ae.parameters() if p.requires_grad],lr=1e-4)
        d=torch.optim.AdamW(critic.parameters(),lr=1e-4)
        stats=refine_update(ae,critic,self.x,g,d,torch.nn.MSELoss(),1.,10.,decode_noise=False,latent_noise=.08)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in stats.values()))
        self.assertFalse(torch.equal(wave,ae.wave.parametrizations.weight.original0))
        for k,v in ae.encoder.state_dict().items():
            torch.testing.assert_close(v,before[k],rtol=0,atol=0)

    def test_hybrid_migration_and_direct_update(self):
        old=ProgressiveCodec(width=8,dim=4,transient_dim=8)
        old.import_core(self.core.state_dict())
        with torch.no_grad():
            for m in old.corrections:m.map.weight.normal_(std=.001)
        hybrid=ProgressiveCodec(width=8,dim=4,transient_dim=16,hybrid=True)
        hybrid.import_enhancement(old.state_dict())
        slow=old.encode_base(self.x).detach()
        fast=torch.randn(1,8,self.x.shape[-1]//64)
        expanded=torch.cat((fast,torch.randn_like(fast)),1)
        z=torch.cat((slow,hybrid.pack_fast(expanded)),1)
        ref=old.decode(torch.cat((slow,old.pack_fast(fast)),1)).detach()
        torch.testing.assert_close(hybrid.decode(z),ref,rtol=0,atol=0)
        zero=torch.cat((slow,torch.zeros_like(z[:,4:])),1)
        torch.testing.assert_close(hybrid.decode(zero),hybrid.decode_base(slow),rtol=0,atol=0)
        opt=torch.optim.AdamW([p for p in hybrid.parameters() if p.requires_grad],lr=.001)
        y=hybrid.decode(hybrid.encode(self.x))
        (y-self.x).square().mean().backward();opt.step()
        self.assertGreater(float(hybrid.residual_direct.wave.weight.abs().sum()),0.)
        torch.testing.assert_close(hybrid.decode(zero),hybrid.decode_base(slow),rtol=0,atol=0)
        for k,v in self.core.state_dict().items():
            torch.testing.assert_close(hybrid.state_dict()[k],v,rtol=0,atol=0)

if __name__=="__main__":unittest.main()
