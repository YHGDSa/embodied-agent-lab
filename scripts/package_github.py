"""Package the tracked public repository; never collect untracked local downloads."""
import argparse
import json
from pathlib import Path
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def build(output):
    if (ROOT/'.git').exists():
        names=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode('utf-8').rstrip('\0').split('\0')
    else:
        manifest=json.loads((ROOT/'PACKAGING_MANIFEST.json').read_text(encoding='utf-8'))
        names=[f['path'] for f in manifest['files']]+['PACKAGING_MANIFEST.json']
    output=output.resolve(); output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in names:
            p=ROOT/name
            assert p.is_file() and not p.is_symlink(),name
            assert not name.startswith(('.git/','.venv','dist/')) and p.name!='.env' and not p.name.startswith('.env.'),name
            z.write(p,'Embodied_AGENT/'+name)
    with zipfile.ZipFile(output) as z: assert z.testzip() is None
    print(json.dumps({'zip':str(output),'files':len(names),'bytes':output.stat().st_size,'experiments_rerun':False}))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'dist/Embodied_AGENT_GitHub.zip')
    build(parser.parse_args().out)
