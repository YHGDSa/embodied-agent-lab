"""Reuse a Windows-stored DeepSeek key, prompting only on first use or --replace-key."""
import argparse
import getpass
import json
import os
import sys
import warnings
from pathlib import Path

from embodied.credentials import load, save, delete
from embodied.m1 import DeepSeekPlanner, run


def main():
    parser = argparse.ArgumentParser(description='DeepSeek runner with Windows Credential Manager')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', default='artifacts/m1/deepseek')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--replace-key', action='store_true')
    parser.add_argument('--forget-key', action='store_true')
    parser.add_argument('--model', help='Optional account model ID; otherwise discovered from API')
    parser.add_argument('--max-tokens', type=int, default=2048)
    parser.add_argument('--thinking', choices=['enabled', 'disabled'], default='disabled')
    args = parser.parse_args()
    if args.forget_key:
        delete()
        print('Stored credential removed.')
        return 0
    stored = load()
    key = None if args.replace_key else (stored[0] if stored else os.getenv('DEEPSEEK_API_KEY'))
    model = args.model or (stored[1] if stored else '') or os.getenv('DEEPSEEK_MODEL', '')
    if not key:
        if not sys.stdin.isatty():
            print('No saved key. Run in an interactive terminal once to store it securely.')
            return 2
        print('Enter key once. It will be saved in Windows Credential Manager for this Windows user.')
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                key = getpass.getpass('DeepSeek API key (hidden): ').strip()
        except getpass.GetPassWarning:
            print('Terminal cannot hide input; cancelled.')
            return 2
        if not key:
            print('Empty key; cancelled.')
            return 2
    # Store before network access so even a failed request never requires retyping.
    save(key, model)
    print('Using Windows Credential Manager; key is not printed or written to project files.')
    planner = DeepSeekPlanner(key=key, model=model or None, max_tokens=args.max_tokens, thinking=args.thinking)
    try:
        planner.discover_model()
    except RuntimeError as exc:
        print(str(exc))
        return 1
    save(key, planner.model)
    key = None
    print('Model:', planner.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print('Running one real API episode (up to 3 planning requests).')
    report = run(args.seed, planner, video=None if args.no_video else str(out / 'demo.mp4'))
    (out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Success:', report['success'])
    if not report['success']:
        errors = [t['error'] for t in report['trace'] if 'error' in t]
        print('Failure:', errors[-1] if errors else 'physical oracle')
    print('Report:', out / 'report.json')
    return 0 if report['success'] else 1


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (KeyboardInterrupt, EOFError):
        print('\nCancelled.')
        raise SystemExit(130)
