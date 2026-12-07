"""24 fixed seeds, paired no-recovery/full loop; faults specified before execution."""
import json
from pathlib import Path
from embodied.m1 import run, RulePlanner, FaultPlanner

out = Path('artifacts/m1/evaluation')
out.mkdir(parents=True, exist_ok=True)
rows = []
for seed in range(24):
    group = ['clean', 'invalid_object', 'drop_after_lift'][seed % 3]
    for recovery in (False, True):
        planner = FaultPlanner() if group == 'invalid_object' else RulePlanner()
        r = run(seed, planner, recovery, fault=group if group == 'drop_after_lift' else None)
        r['group'] = group
        (out / f'{seed:02d}_{int(recovery)}.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
        rows.append({k: r[k] for k in ['seed', 'group', 'recovery', 'success', 'steps']})
summary = []
for group in ['clean', 'invalid_object', 'drop_after_lift']:
    for recovery in (False, True):
        subset = [r for r in rows if r['group'] == group and r['recovery'] == recovery]
        summary.append({'group': group, 'recovery': recovery, 'successes': sum(r['success'] for r in subset),
                        'episodes': len(subset)})
report = {'protocol': '24 fixed seeds, 8 per predefined group; paired recovery off/on; guards and oracle in both arms',
          'planner': 'rule/fault; no DeepSeek API calls', 'summary': summary, 'episodes': rows}
(out / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
