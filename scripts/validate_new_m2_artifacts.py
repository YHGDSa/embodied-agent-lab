"""Validate saved evidence without rerunning policy or simulation."""
import json
from pathlib import Path
import numpy as np
root=Path('artifacts/new_m2')
counts={}
for phase in ['fp32','fp16']:
    p=root/'act'/phase
    episodes=json.loads((p/'episodes.json').read_text())
    summary=json.loads((p/'summary.json').read_text())
    assert [e['seed'] for e in episodes]==list(range(1000,1050))
    assert len(episodes)==50 and sum(e['success'] for e in episodes)==summary['successes']
    refills=pops=0
    for e in episodes:
        rows=[json.loads(x) for x in (p/f"seed_{e['seed']}.jsonl").read_text().splitlines()]
        assert len(rows)==e['steps']<=400
        assert [r['step'] for r in rows]==list(range(e['steps']))
        assert all(len(r['action'])==14 and np.isfinite(r['action']).all() for r in rows)
        assert all((r['forward_cuda_ms'] is not None)==(r['kind']=='refill') for r in rows)
        assert all((r['kind']=='refill')==(r['step']%100==0) for r in rows)
        assert e['success']==any(r['reward']==4 for r in rows)
        refills+=sum(r['kind']=='refill' for r in rows); pops+=sum(r['kind']=='pop' for r in rows)
    assert summary['forward_cuda_ms']['n']==refills
    assert summary['cycle_work_ms']['pop']['n']==pops
    counts[phase]={'episodes':50,'steps':refills+pops,'network_forwards':refills,'queue_pops':pops}
outputs=np.load(root/'act/micro/outputs.npz')
assert outputs['fp32'].shape==outputs['fp16'].shape==(500,1,100,14)
assert np.isfinite(outputs['fp32']).all() and np.isfinite(outputs['fp16']).all()
assert (root/'act/fp32_protocol300_invalid/episodes.json').exists()
result={'passed':True,'counts':counts,'paired_micro_outputs_shape':[500,1,100,14],'invalid_protocol_preserved':True}
(root/'artifact_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(result)
