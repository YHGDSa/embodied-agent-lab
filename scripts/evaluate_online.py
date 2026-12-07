"""Fixed online paired study. Resume preserves completed AND interrupted failures."""
import argparse
import csv
import json
import time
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
    for group in ('normal', 'drop_after_lift'):
        for recovery in (False, True):
            selected = [r for r in rows if r['group'] == group and r['recovery'] == recovery]
            groups.append({'group': group, 'recovery': recovery, 'episodes': len(selected),
                           'successes': sum(r['success'] for r in selected),
                           'first_plan_successes': sum(r['first_plan_success'] for r in selected),
                           'entered_recovery': sum(r['entered_recovery'] for r in selected),
                           'recovery_successes': sum(r['entered_recovery'] and r['success'] for r in selected),
                           **{k: sum(r[k] for r in selected) for k in ('steps', 'api_calls', 'api_wait_seconds', 'total_tokens', 'unknown_usage_calls')},
                           'faults_injected': sum(r['fault_injected'] for r in selected)})
    result = {'protocol': protocol, 'completed_episodes': len(rows), 'expected_episodes': 24,
              'planning_calls': sum(r['api_calls'] for r in rows), 'groups': groups, 'episodes': rows}
    write(out / 'summary.json', result)
    if rows:
        with (out / 'summary.csv').open('w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='artifacts/m1/online_paired')
    p.add_argument('--max-tokens', type=int, default=2048)
    p.add_argument('--thinking', choices=['enabled', 'disabled'], default='disabled')
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    protocol = {'model': 'deepseek-flash', 'seeds': list(range(12)), 'normal_seeds': list(range(6)),
                'drop_seeds': list(range(6,12)), 'max_steps': 600, 'max_tokens': args.max_tokens,
                'thinking': args.thinking, 'timeout_seconds': 45, 'max_planning_requests': 48,
                'arms': {'no_recovery': 1, 'full_recovery': 3},
                'order': 'seed ascending, no recovery then full recovery',
                'video_episodes': ['00_0', '00_1', '06_0', '06_1'],
                'prompt_version': 'm1-original-v1', 'fault': 'first lift then open gripper 20 steps',
                'resume_policy': 'skip completed; interrupted checkpoints become retained failures; never rerun'}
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
    if len(list(out.glob('episode_*.json'))) == 24:
        print('All 24 episodes already recorded; no API requests made.', flush=True)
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
    for seed in range(12):
        for recovery in (False, True):
            name = f'{seed:02d}_{int(recovery)}'
            target = out / f'episode_{name}.json'
            if target.exists():
                continue
            state = {'seed': seed, 'recovery': recovery, 'group': 'normal' if seed < 6 else 'drop_after_lift',
                     'success': False, 'steps': 0, 'trace': [], 'api_metrics': []}
            checkpoint = out / f'checkpoint_{name}.json'
            def persist():
                state['api_metrics'] = planner.metrics
                write(checkpoint, state)
            planner = DeepSeekPlanner(key=key, model='deepseek-flash', max_calls=3 if recovery else 1,
                                      max_tokens=args.max_tokens, thinking=args.thinking, on_metric=persist, prompt_version='m1-original-v1')
            def update(trace, env):
                state.update(trace=list(trace), steps=env.steps, final_scene=env.scene())
                persist()
            persist()
            print('START', name, state['group'], flush=True)
            r = run(seed, planner, recovery, video=str(out / f'video_{name}.mp4') if seed in (0,6) else None,
                    max_steps=600, fault=None if seed < 6 else 'drop_after_lift', on_update=update)
            r['group'] = state['group']
            r['request_config'] = {k: protocol[k] for k in ('model', 'max_tokens', 'thinking', 'timeout_seconds')}
            write(target, r)
            summary = summarize(out, protocol)
            assert summary['planning_calls'] <= 48
            print('END', name, json.dumps(episode_metrics(r)), flush=True)
            categories = [t.get('category','') for t in r['trace'] if 'error' in t]
            fatal = any(c in ('http_400','http_401','http_402','http_403','http_404','http_422','interrupted') for c in categories)
            service = any(c == 'network_error' or c == 'http_429' or c.startswith('http_5') for c in categories)
            consecutive_service_failures = consecutive_service_failures + 1 if service and not r['success'] else 0
            if fatal or consecutive_service_failures >= 3:
                write(out / 'blocked.json', {'episode': name, 'categories': categories, 'completed': summary['completed_episodes']})
                print('STOP: fatal request/interruption or 3 consecutive service-failed episodes. Data saved.', flush=True)
                return
    print('COMPLETE 24 episodes', flush=True)

if __name__ == '__main__':
    main()
