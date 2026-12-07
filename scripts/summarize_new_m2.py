"""Summarize retained measurements without rerunning episodes."""
import json
import time
from pathlib import Path
import numpy as np

root=Path('artifacts/new_m2')
def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
result={'training_updates':0,'checkpoint':read(root/'checkpoint_source.json'),'contract_checks':read(root/'contract_checks.json'),'configurations':{}}
for phase in ['smoke','fp32','fp16','paced','micro']:
    p=root/'act'/phase
    if not (p/'summary.json').exists(): continue
    summary=read(p/'summary.json')
    samples=[json.loads(line) for line in (p/'gpu_samples.jsonl').read_text().splitlines()]
    summary['whole_gpu_mib_first_sample']=samples[0].get('used_mib')
    summary['whole_gpu_mib_sample_max']=max(s.get('used_mib',0) for s in samples)
    summary['rss_mib_sample_max']=max(s['rss_mib'] for s in samples)
    summary['cpu_percent_sample_max']=max(s['cpu_percent'] for s in samples)
    if phase=='paced':
        steps=[json.loads(line) for line in (p/'seed_1000.jsonl').read_text().splitlines()]
        intervals=np.diff([s['observed_at_monotonic'] for s in steps])*1000
        summary['actual_step_interval_ms']={f'p{q}':float(np.percentile(intervals,q)) for q in [50,95,99]}
        summary['actual_control_hz']=1000/float(intervals.mean())
    result['configurations'][phase]=summary
if 'fp16' in result['configurations']:
    b={x['seed']:x['success'] for x in read(root/'act/fp32/episodes.json')}
    o={x['seed']:x['success'] for x in read(root/'act/fp16/episodes.json')}
    result['paired']={'pass_to_fail':sum(b[k] and not o[k] for k in b),'fail_to_pass':sum(not b[k] and o[k] for k in b),'net_success_change':sum(o.values())-sum(b.values())}
    result['fp16_success_gate_passed']=result['paired']['net_success_change']>=-2
if 'micro' in result['configurations']:
    micro=result['configurations']['micro']; fp32=micro['fp32']; fp16=micro['fp16']
    result['micro_decision_p95_improvement']=1-fp16['chunk_end_to_end_ms']['p95']/fp32['chunk_end_to_end_ms']['p95']
    result['micro_allocated_reduction']=1-fp16['allocated_peak_mib']/fp32['allocated_peak_mib']
    result['optimization_engineering_gate_passed']=result.get('fp16_success_gate_passed',False) and (result['micro_decision_p95_improvement']>=.1 or result['micro_allocated_reduction']>=.2)
start=read(root/'run_started.json')
result['elapsed_s_at_summary']=time.time()-start['started_epoch']
result['primary_budget_s']=start['primary_budget_s']
result['optional_ort']='not executed; FP16 is the selected minimal optimization path'
result['backup']='not activated if ACT FP32 passes 35/50'
(root/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result,indent=2))
