import argparse
import json
from pathlib import Path
from embodied.m1 import run, RulePlanner, FaultPlanner, DeepSeekPlanner

p = argparse.ArgumentParser()
p.add_argument('--planner', choices=['rule', 'fault', 'deepseek'], default='rule')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--out', default='artifacts/m1')
p.add_argument('--video', action='store_true')
p.add_argument('--no-recovery', action='store_true')
a = p.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
planner = {'rule': RulePlanner, 'fault': FaultPlanner, 'deepseek': DeepSeekPlanner}[a.planner]()
r = run(a.seed, planner, not a.no_recovery, str(out / 'demo.mp4') if a.video else None)
(out / 'report.json').write_text(json.dumps(r, indent=2), encoding='utf-8')
print(json.dumps({k: r[k] for k in ['seed', 'planner', 'success', 'steps', 'lift_verified']}))
raise SystemExit(0 if r['success'] else 1)
