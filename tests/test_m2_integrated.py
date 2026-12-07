import unittest
import numpy as np
import torch
from embodied.m2_integrated import weighted_l1,dataset,history_features,HistoryMLP
from embodied.m2 import statistics

class Integrated(unittest.TestCase):
    def test_weighted_loss_mask_denominators(self):
        pred=torch.ones(2,8,4,requires_grad=True);target=torch.zeros_like(pred);mask=torch.zeros(2,8);mask[:,0]=1;mask[0,1:3]=1
        loss=weighted_l1(pred,target,mask);self.assertAlmostEqual(float(loss.detach()),1,places=6);loss.backward()
        self.assertEqual(float(pred.grad[1,1:].abs().sum()),0)
        mask[:,1:]=0;self.assertAlmostEqual(float(weighted_l1(pred,target,mask).detach()),.7,places=6)
    def test_history_episode_boundary_and_rollout_alignment(self):
        def ep(v):return {'obs':np.ones((3,25))*v,'goal':np.ones((3,3))*v,'action':np.ones((3,4))*v}
        episodes=[ep(1),ep(9)];stats=statistics(episodes);x,y,m=dataset(episodes,stats,True)
        for offset,e in zip((0,3),episodes):
            expected=history_features(e['obs'][0],e['goal'][0],stats,e['obs'][0],e['goal'][0],np.zeros(4))
            np.testing.assert_array_equal(x[offset].numpy(),expected)
        self.assertEqual(x.shape,(6,60));self.assertLess(sum(p.numel() for p in HistoryMLP().parameters()),500000)
        np.testing.assert_array_equal(x[1].numpy(),history_features(episodes[0]['obs'][1],episodes[0]['goal'][1],stats,episodes[0]['obs'][0],episodes[0]['goal'][0],episodes[0]['action'][0]))
    def test_checkpoint_history_shape(self):
        import tempfile
        from pathlib import Path
        m=HistoryMLP().eval();x=torch.randn(2,60)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.pt';torch.save(m.state_dict(),p);n=HistoryMLP().eval();n.load_state_dict(torch.load(p,weights_only=True))
            torch.testing.assert_close(m(x),n(x),rtol=0,atol=0)

class IntegratedArtifacts(unittest.TestCase):
    def test_persisted_logs_and_fixed_split_statistics(self):
        import json
        from pathlib import Path
        root=Path('artifacts/m2/integrated_v1')
        original=torch.load('artifacts/m2/pilot/training/checkpoint.pt',weights_only=True)['statistics']
        for name in ('A','B_history'):
            folder=root/name
            loss=[json.loads(line) for line in (folder/'loss.jsonl').read_text().splitlines()]
            self.assertEqual(len(loss),5000);self.assertEqual(loss[-1]['step'],5000)
            ckpt=torch.load(folder/'checkpoint.pt',weights_only=True)
            for k,v in original.items():torch.testing.assert_close(v,ckpt['statistics'][k],rtol=0,atol=0)
            tele=json.loads((folder/'telemetry.json').read_text())
            self.assertEqual(tele['checkpoint_reload_error'],0)
            self.assertTrue((folder/'gpu_samples.jsonl').stat().st_size>0)
            for group,seeds in [('train',range(100,116)),('validation',range(116,120))]:
                r=json.loads((folder/f'{group}_H1.json').read_text());self.assertEqual([x['seed'] for x in r],list(seeds))
        self.assertFalse(list(root.rglob('unseen_*H*.json')))
        budget=json.loads((root/'budget.json').read_text());self.assertEqual(budget['training_attempts'],2);self.assertLess(budget['elapsed_from_first_optimizer'],1200)
