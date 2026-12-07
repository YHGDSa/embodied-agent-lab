"""Build a public source/evidence ZIP without changing historical experiments.

Uses only the Python standard library; never reads credentials or calls the API.
"""
import argparse
from collections import Counter
from datetime import date
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
TOP_FILES = (
    'README.md', 'README_HISTORY_2026-12-06.md', 'AGENTS.md',
    'requirements-sim.txt', 'requirements-sim-lock.txt', 'requirements-m2-lock.txt',
)
FOLDERS = ('docs', 'embodied', 'scripts', 'tests', 'artifacts')
TEXT = {'.md', '.txt', '.py', '.json', '.jsonl', '.csv'}
ALLOWED = TEXT | {'.mp4', '.png', '.jpg', '.npz', '.pt'}
SKIP = {'__pycache__', '.pytest_cache', '.git', 'node_modules'}
PUBLIC_IGNORE = '''.venv*/
__pycache__/
*.py[cod]
.pytest_cache/
.env
.env.*
!.env.example
dist/
artifacts/local/
'''
INTRO = '''
## 项目结构与运行

本包包含核心源码、测试、依赖快照、阶段报告，以及现有 M1/M2 数据、权重、Trace 和视频。
这里的观测来自仿真真值，M1 技能由脚本控制；M2 是自实现状态策略，不能称为视觉 ACT。

```mermaid
flowchart LR
    A[MuJoCo 仿真状态 JSON] --> B[DeepSeek 技能规划]
    B --> C[Schema 与工作空间护栏]
    C --> D[脚本技能 / 物理 step]
    D --> E[独立物理 Oracle]
    E -->|失败及剩余状态| B
    E --> F[Trace / 指标 / 视频]
```

| 目录 | 内容 |
| --- | --- |
| `embodied/` | M1 仿真封装、规划契约、护栏、Oracle；封存的 M2 状态策略实现 |
| `scripts/` | 运行、评测、历史训练、离线剪辑和打包入口 |
| `tests/` | 单元测试、物理闭环测试、数据与历史结果一致性检查 |
| `docs/` | 阶段结论、失败边界、素材来源、历史决策 |
| `artifacts/` | 原有实验数据、结果、权重与展示素材 |

### Windows / Python 3.11 离线演示

已验证环境为 Windows 原生 Python 3.11、MuJoCo 3.3.7、FetchPickAndPlace-v4。
在解压后的项目根目录运行：

```powershell
python -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements-sim-lock.txt
.\\.venv\\Scripts\\python.exe -m scripts.run_m1 --planner rule --seed 42 --video --out artifacts/local/demo
.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -p test_m1.py -v
```

此入口是规则规划器离线演示，不调用 DeepSeek，不代表学习策略结果。
输出写入 `artifacts/local/`，保留包内历史实验记录。

### 可选的真实 API 单回合

```powershell
.\\.venv\\Scripts\\python.exe -m scripts.secure_deepseek --out artifacts/local/deepseek
```

首次通过终端隐藏输入自己的 API Key，脚本保存到当前 Windows 用户的凭据管理器。
该命令会调用真实 API 并产生费用；模型可用性由当前账号发现，也可用 `--model` 指定。
导出包不包含凭据。默认流程采用完整剩余计划契约 v2。

### 历史 M2 与完整测试

`requirements-m2-lock.txt` 是本机历史环境快照，包含 `torch==2.11.0+cu128`；
CUDA 版 PyTorch 需使用匹配的 wheel 源安装，该快照并非跨平台一键安装承诺。
在具备相应 M2 依赖的环境中，可运行 `python -m unittest discover -s tests -v`。
M2 测试使用包内现有数据和 checkpoint；所有历史训练命令仅供追溯，路线已封存。
视频剪辑脚本另依赖 Pillow 与 Windows 微软雅黑字体；现有成片可直接播放。

### 上传 GitHub

解压 ZIP，将 `Embodied_AGENT/` 内的文件作为仓库根目录提交；ZIP 是交付容器。
包内 `.gitignore` 已保留随包交付的实验资产，只忽略本地环境、凭据、缓存和新演示输出。
打包范围和隐私处理见 [公开导出说明](GITHUB_PACKAGE.md)。

'''


def public_text(name, data):
    if name.startswith('artifacts/'):
        return data
    value = data.decode('utf-8-sig')
    if name == 'docs/EMBODIED_AI_HANDOFF_2026-12-06.md':
        value, count = re.subn(
            r'## 1\..*?(?=## 2\.)',
            '## 1. 公开导出说明\n\n个人背景、简历路径与求职联系信息已在公开副本中省略。\n\n',
            value, count=1, flags=re.S,
        )
        if count != 1:
            raise ValueError('Cannot locate private handoff section')
    if name.endswith(('.md', '.txt')) and not name.startswith('artifacts/'):
        value = re.sub(r'\b[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\b',
                       '[内部会话标识已省略]', value)
        value = re.sub(r'ubuntu:/data/AgentWorkspace/[^`\s]+',
                       'docs/EMBODIED_AI_HANDOFF_2026-12-06.md', value)
    if name == 'README.md' and '## 项目结构与运行' not in value:
        value += INTRO
    return value.encode('utf-8')


def check_text(name, data):
    value = data.decode('utf-8-sig')
    patterns = (
        r'(?i)\bsk-[a-z0-9_-]{16,}',
        r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',
        r'(?i)\bgh[pousr]_[a-z0-9]{30,}',
        r'(?i)\bgithub_pat_[a-z0-9_]{30,}',
        r'(?i)\bAKIA[A-Z0-9]{16}\b',
    )
    if any(re.search(p, value) for p in patterns):
        raise ValueError(f'Potential credential pattern in {name}; contents suppressed')
    if '\ufffd' in value:
        raise ValueError(f'Invalid replacement character in {name}')


def build(output):
    files = {}
    omitted = Counter()
    candidates = [ROOT / p for p in TOP_FILES]
    for folder in FOLDERS:
        candidates.extend(sorted((ROOT / folder).rglob('*')))
    for p in candidates:
        if not p.is_file():
            continue
        name = p.relative_to(ROOT).as_posix()
        if any(part in SKIP for part in p.relative_to(ROOT).parts):
            omitted['cache'] += 1
            continue
        if p.is_symlink() or p.name.startswith('.env') or p.suffix not in ALLOWED:
            raise ValueError(f'Unexpected file requires review: {name}')
        data = p.read_bytes()
        if p.suffix in TEXT:
            data = public_text(name, data)
            check_text(name, data)
        files[name] = data
    files['.gitignore'] = PUBLIC_IGNORE.encode('utf-8')
    note = '''# GitHub 公开导出说明

本包为既有阶段交付快照：未重新训练、扩采、调用 API 或生成新的评测成绩。
M1 正常场景真实 API 闭环通过，恢复收益未充分验证；M2 学习闭环失败并已封存。

包含源码、测试、报告、依赖快照，以及全部现有 artifacts 文件，包括失败记录、
旧权重与旧遥测缺项。实验 artifacts 按原始字节保留。

未纳入虚拟环境、Python 缓存、Git 元数据、本地凭据或 .env 文件。
公开文档副本省略交接文件中的个人背景/简历/求职联系信息及内部会话标识，
并将远程交接绝对路径改为包内文档路径；源项目中的原文件保持不变。
根 README 增加项目结构、运行和上传说明，.gitignore 改为允许跟踪随包实验资产。

PACKAGING_MANIFEST.json 列出全部其他文件及字节数，供核对打包范围。
scripts/package_github.py 可从此快照再次导出；每次打包均检查 ZIP CRC、JSON 格式、
Python 语法及 Markdown 本地文件链接。历史文档内的机器路径和外部来源不是包内链接。

未新增许可证或代替作者选择开源授权。依赖软件仍遵循各自许可证。
'''
    files['GITHUB_PACKAGE.md'] = note.encode('utf-8')
    manifest = {
        'date': date.today().isoformat(), 'kind': 'public-source-and-existing-evidence',
        'experiments_rerun': False, 'source_artifact_files': sum(n.startswith('artifacts/') for n in files),
        'excluded_cache_files': omitted['cache'],
        'files': [{'path': n, 'bytes': len(d)} for n, d in sorted(files.items())],
    }
    files['PACKAGING_MANIFEST.json'] = json.dumps(manifest, indent=2, ensure_ascii=False).encode('utf-8')
    validate(files)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Validate in memory before replacing any previously generated deliverable.
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name, data in sorted(files.items()):
            z.writestr('Embodied_AGENT/' + name, data)
    with zipfile.ZipFile(buffer) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f'ZIP CRC failure: {bad}')
    output.write_bytes(buffer.getvalue())
    print(json.dumps({'zip': str(output), 'files': len(files), 'bytes': output.stat().st_size,
                      'artifact_files': manifest['source_artifact_files'],
                      'checks': ['public-text scan', 'Python syntax', 'JSON', 'Markdown links', 'ZIP CRC']},
                     ensure_ascii=False))


def validate(files):
    import posixpath
    for name, data in files.items():
        if name.endswith('.py'):
            compile(data, name, 'exec')
        if name.endswith('.json'):
            json.loads(data)
        if name.endswith('.jsonl'):
            for line in data.decode('utf-8').splitlines():
                if line.strip():
                    json.loads(line)
        if name.endswith('.md'):
            for target in re.findall(r'\]\(([^)]+)\)', data.decode('utf-8')):
                target = target.split('#', 1)[0].strip('<>')
                if not target or ':' in target or target.startswith('/'):
                    continue
                resolved = posixpath.normpath(str(PurePosixPath(name).parent / target))
                if resolved not in files:
                    raise ValueError(f'Broken Markdown link in {name}: {target}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'dist' / 'Embodied_AGENT_GitHub_2026-12-07.zip')
    build(parser.parse_args().out.resolve())
