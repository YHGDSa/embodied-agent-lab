import unittest
import json
from pathlib import Path
import numpy as np
import torch
from embodied.m2 import normalize_state,examples,rollout_chunk,decode_actions,StateChunkTransformer

class AdapterFix(unittest.TestCase):
    def test_original_training_order_all_episodes_and_old_difference(self):
        p=Path('artifacts/m2/pilot');ckpt=torch.load(p/'training'/'checkpoint.pt',weights_only=True)
        stats={k:v.numpy() for k,v in ckpt['statistics'].items()};split=json.loads((p/'split.json').read_text());old_delta=0.
        for seed in sum(split.values(),[]):
            d=dict(np.load(p/f'episode_{seed}'/'transitions.npz'))
            raw=np.concatenate((d['obs'],d['goal']),axis=1)
            original=((raw-stats['x_mean'])/stats['x_std']).astype('float32')
            shared=normalize_state(d['obs'],d['goal'],stats)
            np.testing.assert_array_equal(shared,original)
            np.testing.assert_array_equal(examples([d],stats)[0].numpy(),original)
            old=(raw.astype('float32')-stats['x_mean'])/stats['x_std']
            old_delta=max(old_delta,float(abs(shared-old).max()))
        self.assertGreater(old_delta,.004)
    def test_single_batch_all_chunk_alignment(self):
        torch.set_num_threads(4);p=Path('artifacts/m2/pilot');c=torch.load(p/'training'/'checkpoint.pt',weights_only=True)
        stats={k:v.numpy() for k,v in c['statistics'].items()};m=StateChunkTransformer().cuda().eval();m.load_state_dict(c['model'])
        d=dict(np.load(p/'episode_100'/'transitions.npz'));x=examples([d],stats)[0]
        with torch.inference_mode():pred=m(x[:1].cuda())[0].cpu().numpy()
        expected,_=decode_actions(pred,stats);actual,_,z=rollout_chunk(m,stats,d['obs'][0],d['goal'][0])
        np.testing.assert_array_equal(actual,expected);np.testing.assert_array_equal(z,x[0].numpy())
        self.assertEqual(actual.shape,(8,4))
