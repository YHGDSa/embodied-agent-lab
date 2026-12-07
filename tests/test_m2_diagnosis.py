import json
import unittest
from pathlib import Path
import numpy as np
import torch
from embodied.m2 import StateChunkTransformer,examples
from embodied.m2_diagnosis import phases,rollout_adapter,feature_names

class Diagnosis(unittest.TestCase):
    def test_phase_reconstruction_and_windows_budget(self):
        out=Path('artifacts/m2/diagnosis_v1')
        protocol=json.loads((out/'protocol.json').read_text())
        self.assertEqual(len(protocol['windows']),12)
        summary=json.loads((out/'probe_summary.json').read_text())
        self.assertEqual(summary['learned_steps'],240)
        for seed in range(100,104):
            d=dict(np.load(f'artifacts/m2/pilot/episode_{seed}/transitions.npz'))
            labels=phases(d)
            self.assertEqual(set(labels),{'approach','pick','lift','transport','release','retreat'})
        for p in out.glob('probe_1*.json'):
            r=json.loads(p.read_text());self.assertEqual(r['prefix_max_obs_error'],0)
            self.assertLessEqual(r['learned_steps'],20)
    def test_adapter_uses_source_and_does_not_mutate_weights(self):
        torch.set_num_threads(4)
        checkpoint=torch.load('artifacts/m2/pilot/training/checkpoint.pt',weights_only=True)
        m=StateChunkTransformer().cuda().eval();m.load_state_dict(checkpoint['model'])
        snapshot={k:v.clone() for k,v in m.state_dict().items()}
        stats={k:v.numpy() for k,v in checkpoint['statistics'].items()}
        d=dict(np.load('artifacts/m2/pilot/episode_100/transitions.npz'))
        action,raw,z=rollout_adapter(m,stats,d['obs'][0],d['goal'][0])
        np.testing.assert_array_equal(z,(np.r_[d['obs'][0],d['goal'][0]].astype('float32')-stats['x_mean'])/stats['x_std'])
        np.testing.assert_array_equal(action,np.clip(raw,-1,1));self.assertEqual(action.shape,(4,))
        for k,v in m.state_dict().items():torch.testing.assert_close(v,snapshot[k],rtol=0,atol=0)
        self.assertEqual(len(feature_names()),28)
