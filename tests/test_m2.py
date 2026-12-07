import unittest
import numpy as np
import torch
from embodied.m2 import examples,statistics,masked_loss,StateChunkTransformer

class Data(unittest.TestCase):
    def episode(self,n,value):
        return {'obs':np.ones((n,25))*value,'goal':np.ones((n,3))*value,'action':np.ones((n,4))*value}
    def test_episode_boundary_padding_and_mask(self):
        episodes=[self.episode(3,1),self.episode(2,9)];stats=statistics(episodes)
        x,y,m=examples(episodes,stats)
        self.assertEqual(m.sum(1).tolist(),[3,2,1,2,1])
        self.assertTrue(torch.equal(y[2,1:],torch.zeros(7,4)))
        pred=torch.zeros_like(y,requires_grad=True);loss=masked_loss(pred,y,m);loss.backward()
        self.assertEqual(float(pred.grad[2,1:].abs().sum()),0)
        self.assertAlmostEqual(float(loss),float(((y*y)*m[:,:,None]).sum()/(m.sum()*4)),places=6)
    def test_train_only_statistics(self):
        train=[self.episode(3,1)];validation=[self.episode(2,1000)]
        stats=statistics(train);examples(validation,stats)
        np.testing.assert_array_equal(stats['x_mean'],np.ones(28))
        self.assertTrue(np.all(stats['x_std']>=1e-6))
    def test_shapes_finite_gradient(self):
        model=StateChunkTransformer();result=model(torch.randn(2,28))
        self.assertEqual(result.shape,(2,8,4));result.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
    def test_saved_transition_alignment(self):
        import json
        from scripts.collect_m2_pilot import ROOT
        split=json.loads((ROOT/'split.json').read_text())
        self.assertFalse(set(split['train'])&set(split['validation']))
        for seed in sum(split.values(),[]):
            d=np.load(ROOT/f'episode_{seed}'/'transitions.npz')
            np.testing.assert_array_equal(d['next_obs'][:-1],d['obs'][1:])
            self.assertEqual(d['action'].shape[1],4)
            np.testing.assert_allclose(np.diff(d['sim_time']),.04)
            self.assertTrue(np.isfinite(d['action']).all() and np.max(abs(d['action']))<=1)

class Serialization(unittest.TestCase):
    def test_checkpoint_safe_reload_version_is_plain_string(self):
        import tempfile
        from pathlib import Path
        model=StateChunkTransformer().eval()
        x=torch.randn(2,28)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'checkpoint.pt'
            torch.save({'model':model.state_dict(),'config':{'torch':str(torch.__version__)}},p)
            checkpoint=torch.load(p,weights_only=True)
            other=StateChunkTransformer().eval();other.load_state_dict(checkpoint['model'])
            with torch.no_grad():torch.testing.assert_close(model(x),other(x),rtol=0,atol=0)
