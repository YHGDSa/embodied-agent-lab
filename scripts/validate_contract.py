"""Fixed online paired study. Resume preserves completed AND interrupted failures."""
import argparse
import csv
import json
import time
from collections import Counter
from embodied.planning_contract import FULL_PLAN_VERSION, FULL_PLAN_PROMPT
from pathlib import Path
from embodied.credentials import load
from embodied.m1 import DeepSeekPlanner, run


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def episode_metrics(r):
    calls = r.get('api_metrics', [])
    errors = [t for t in r.get('trace', []) if 'error' in t]
    plans = [t for t in r.get('trace', []) if t['state'] == 'plan']
    return {'seed': r['seed'], 'group': r['group'], 'recovery': r['recovery'],
            'success': r['success'], 'first_plan_success': bool(r['success'] and len(plans) == 1),
            'entered_recovery': len(plans) > 1, 'steps': r.get('steps', 0),
            'api_calls': len(calls), 'api_wait_seconds': sum(c.get('latency_seconds', 0) for c in calls),
            'total_tokens': sum((c.get('usage') or {}).get('total_tokens', 0) for c in calls),
            'prompt_tokens': sum((c.get('usage') or {}).get('prompt_tokens', 0) for c in calls),
            'completion_tokens': sum((c.get('usage') or {}).get('completion_tokens', 0) for c in calls),
            'unknown_usage_calls': sum(c.get('usage') is None for c in calls),
            'failure_category': '' if r['success'] else errors[-1].get('category', 'unknown') if errors else 'interrupted',
            'failure_reason': '' if r['success'] else errors[-1]['error'] if errors else 'interrupted',
            'fault_injected': any(t['state'] == 'fault_injected' for t in r.get('trace', []))}


def summarize(out, protocol):
    reports = [json.loads(p.read_text(encoding='utf-8')) for p in sorted(out.glob('episode_*.json'))]
    rows = [episode_metrics(r) for r in reports]
    groups = []
    for group in ('normal',):
        for recovery in (False, True):
            selected = [r for r in rows if r['group'] == group and r['recovery'] == recovery]
            groups.append({'group': group, 'recovery': recovery, 'episodes': len(selected),
                           'successes': sum(r['success'] for r in selected),
                           'first_plan_successes': sum(r['first_plan_success'] for r in selected),
                           'entered_recovery': sum(r['entered_recovery'] for r in selected),
                           'recovery_successes': sum(r['entered_recovery'] and r['success'] for r in selected),
                           **{k: sum(r[k] for r in selected) for k in ('steps', 'api_calls', 'api_wait_seconds', 'total_tokens', 'unknown_usage_calls')},
                           'faults_injected': sum(r['fault_injected'] for r in selected),
                           'recovery_requests': sum(max(0,r['api_calls']-1) for r in selected)})
    result = {'protocol': protocol, 'completed_episodes': len(rows), 'expected_episodes': protocol['expected_episodes'],
              'planning_calls': sum(r['api_calls'] for r in rows), 'groups': groups, 'episodes': rows}
    distribution = Counter()
    for report in reports:
        plans = [t['plan'] for t in report.get('trace',[]) if t['state']=='validate']
        sequence = ' -> '.join(a['skill'] for a in plans[0]['actions']) if plans else '<no valid plan>'
        distribution[sequence] += 1
    result['first_plan_action_distribution'] = dict(distribution)
    result['failure_reasons'] = dict(Counter(r['failure_reason'] for r in rows if not r['success']))
    write(out / 'summary.json', result)
    if rows:
        with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', choices=['development','evaluation'], required=True)
    args = p.parse_args()
    root = Path('artifacts/m1/contract_v2')
    out = root / args.stage
    out.mkdir(parents=True, exist_ok=True)
    development = args.stage == 'development'
    seeds = list(range(12,16)) if development else list(range(16,28))
    arms = (True,) if development else (False,True)
    if not development:
        dev = root / 'development' / 'summary.json'
        if not dev.exists() or json.loads(dev.read_text())['completed_episodes'] != 4:
            raise RuntimeError('Development must finish exactly 4 recorded episodes first')
        selection = {'prompt_version': FULL_PLAN_VERSION, 'reason': 'development completed; retain v2 without tuning',
                     'development_seeds':list(range(12,16)), 'evaluation_seeds':seeds}
        selection_path = root / 'selected_version.json'
        if selection_path.exists() and json.loads(selection_path.read_text()) != selection:
            raise RuntimeError('Selected version differs from existing evaluation')
        if not selection_path.exists():
            write(selection_path,selection)
    protocol = {'model':'deepseek-flash','stage':args.stage,'seeds':seeds,'normal_seeds':seeds,
                'drop_seeds':[], 'max_steps':600,'max_tokens':2048,'thinking':'disabled','timeout_seconds':45,
                'max_planning_requests':12 if development else 48,'global_request_limit':60,
                'expected_episodes':4 if development else 24,
                'arms':{'full_recovery':3} if development else {'no_recovery':1,'full_recovery':3},
                'order':'seed ascending, no recovery then full recovery when paired',
                'video_episodes':[], 'prompt_version':FULL_PLAN_VERSION, 'system_prompt':FULL_PLAN_PROMPT,
                'fault':None,'resume_policy':'skip all completed; interrupted checkpoints retained as failures'}
    protocol_path = out / 'protocol.json'
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding='utf-8')) != protocol:
            raise RuntimeError('Protocol differs from existing study; refusing mixed configurations')
    else:
        write(protocol_path, protocol)
    # A killed/incomplete episode is retained as a failure, never silently rerun.
    for checkpoint in out.glob('checkpoint_*.json'):
        target = out / checkpoint.name.replace('checkpoint_', 'episode_')
        if not target.exists():
            state = json.loads(checkpoint.read_text(encoding='utf-8'))
            state.update(success=False)
            state.setdefault('trace', []).append({'state': 'failed', 'category': 'interrupted', 'error': 'process interrupted; episode retained'})
            write(target, state)
    summarize(out, protocol)
    if len(list(out.glob('episode_*.json'))) == protocol['expected_episodes']:
        print('Stage already recorded; no API requests made.', flush=True)
        return
    saved = load()
    if not saved:
        raise RuntimeError('Saved Windows credential not found; no input requested')
    key = saved[0]
    discovery = DeepSeekPlanner(key=key, model='deepseek-flash')
    try:
        discovery.discover_model()
    finally:
        # Separate discovery ledger; does not consume the planning budget.
        with (out / 'discovery.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(discovery.discovery_metrics) + '\n')
    consecutive_service_failures = 0
    for seed in seeds:
        for recovery in arms:
            name = f'{seed:02d}_{int(recovery)}'
            target = out / f'episode_{name}.json'
            if target.exists():
                continue
            state = {'seed': seed, 'recovery': recovery, 'group': 'normal',
                     'success': False, 'steps': 0, 'trace': [], 'api_metrics': []}
            checkpoint = out / f'checkpoint_{name}.json'
            def persist():
                state['api_metrics'] = planner.metrics
                other_calls = sum(len(json.loads(f.read_text()).get('api_metrics',[]))
                                  for f in root.glob('*/episode_*.json') if f != target)
                if other_calls + len(planner.metrics) > 60:
                    raise RuntimeError('Global planning budget exceeded')
                write(checkpoint, state)
            planner = DeepSeekPlanner(key=key, model='deepseek-flash', max_calls=3 if recovery else 1,
                                      max_tokens=2048, thinking='disabled', on_metric=persist, prompt_version=FULL_PLAN_VERSION)
            def update(trace, env):
                state.update(trace=list(trace), steps=env.steps, final_scene=env.scene())
                persist()
            persist()
            print('START', name, state['group'], flush=True)
            r = run(seed, planner, recovery, video=None,
                    max_steps=600, fault=None, on_update=update)
            r['group'] = state['group']
            r['request_config'] = {k: protocol[k] for k in ('model', 'max_tokens', 'thinking', 'timeout_seconds')}
            write(target, r)
            summary = summarize(out, protocol)
            assert summary['planning_calls'] <= protocol['max_planning_requests']
            print('END', name, json.dumps(episode_metrics(r)), flush=True)
            categories = [t.get('category','') for t in r['trace'] if 'error' in t]
            fatal = any(c in ('http_400','http_401','http_402','http_403','http_404','http_422','interrupted') for c in categories)
            service = any(c == 'network_error' or c == 'http_429' or c.startswith('http_5') for c in categories)
            consecutive_service_failures = consecutive_service_failures + 1 if service and not r['success'] else 0
            if fatal or consecutive_service_failures >= 3:
                write(out / 'blocked.json', {'episode': name, 'categories': categories, 'completed': summary['completed_episodes']})
                print('STOP: fatal request/interruption or 3 consecutive service-failed episodes. Data saved.', flush=True)
                return
    print('COMPLETE ' + args.stage, flush=True)

if __name__ == '__main__':
    main()
