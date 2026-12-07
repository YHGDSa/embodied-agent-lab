"""Fetch only the approved official ACT checkpoint after simulation passes."""
from pathlib import Path
import json
import requests
import time

root = Path('artifacts/new_m2')
assert (root / 'sim_smoke.json').exists(), 'Simulation must pass first'
dest = root / 'checkpoints/act_official_legacy'
dest.mkdir(parents=True, exist_ok=True)
rev = 'ba73b2766f1371cdc133ca4efb97eb090d744625'
base = f'https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human/resolve/{rev}/'
for filename in ['config.json', 'model.safetensors']:
    target = dest / filename
    if target.exists():
        continue
    started = time.time()
    with requests.get(base + filename, stream=True, timeout=60) as response, target.with_suffix('.partial').open('wb') as f:
        response.raise_for_status()
        count = 0
        for data in response.iter_content(1024 * 1024):
            count += len(data)
            assert count <= 250_000_000, 'Download budget exceeded'
            f.write(data)
    target.with_suffix('.partial').replace(target)
    print(filename, count, round(time.time()-started, 2), flush=True)
assert (dest / 'model.safetensors').stat().st_size == 206766560
(root / 'checkpoint_source.json').write_text(json.dumps({'repo':'lerobot/act_aloha_sim_transfer_cube_human','revision':rev,'files':{p.name:p.stat().st_size for p in dest.iterdir()}},indent=2),encoding='utf-8')
