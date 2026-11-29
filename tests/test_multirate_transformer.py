"""CPU regression tests for causal grouping, density and cached generation."""
import unittest
import torch
from multirate_transformer import MultiRateTransformer, Mixture, pack, unpack, score


class MultiRateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.model=MultiRateTransformer(slow_dim=8,fast_dim=4,factor=16,width=32,
            layers=2,local_width=32,local_layers=2,components=3,context=8).eval()
        self.z=torch.randn(2,5,self.model.dim)

    def test_phase_major_roundtrip(self):
        slow,fast=unpack(self.z,8,4,16)
        self.assertEqual(fast.shape,(2,5,16,4))
        torch.testing.assert_close(pack(slow,fast),self.z)
        torch.testing.assert_close(fast[0,0,1],self.z[0,0,12:16])

    def test_global_strict_causality(self):
        original=self.model.global_states(self.z)
        changed=self.z.clone();changed[:,2:]+=100
        torch.testing.assert_close(original[:,:3],self.model.global_states(changed)[:,:3])

    def test_local_strict_causality(self):
        slow,fast=unpack(self.z,8,4,16)
        h=self.model.global_states(self.z)
        p=self.model.local_params(h,slow,fast)
        changed=fast.clone();changed[:,:,6:]+=100
        q=self.model.local_params(h,slow,changed)
        for a,b in zip(p,q):torch.testing.assert_close(a[:,:,:7],b[:,:,:7])

    def test_cache_matches_full_attention(self):
        m=self.model
        full=m.global_states(self.z)
        caches=[None]*len(m.global_blocks);states=[]
        for i in range(self.z.shape[1]):
            h=m.bos.expand(2,-1,-1) if i==0 else m.global_input(self.z[:,i-1:i])
            for j,block in enumerate(m.global_blocks):
                h,caches[j]=block(h,caches[j],i,m.context)
            states.append(m.global_norm(h))
        torch.testing.assert_close(torch.cat(states,1),full,atol=2e-6,rtol=2e-5)

    def test_sample_matches_teacher_forced_mean(self):
        m=self.model
        z=m.generate(3,batch=2,temperature=0)
        sp,fp=m(z)
        slow,fast=unpack(z,8,4,16)
        torch.testing.assert_close(slow,Mixture.mean(sp),atol=3e-6,rtol=2e-5)
        torch.testing.assert_close(fast,Mixture.mean(fp),atol=3e-6,rtol=2e-5)

    def test_loss_and_stochastic_sampling(self):
        m=self.model.train()
        loss=m.loss(self.z);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))
        g=torch.Generator().manual_seed(5)
        a=m.generate(2,generator=g)
        b=m.generate(2,generator=torch.Generator().manual_seed(5))
        c=m.generate(2,generator=torch.Generator().manual_seed(6))
        torch.testing.assert_close(a,b)
        self.assertFalse(torch.equal(a,c))
        self.assertTrue(torch.isfinite(a).all())
        self.assertIn("slow_only",score(m,self.z))

if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
