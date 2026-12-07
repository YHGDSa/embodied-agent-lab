<p align="right"><a href="README.zh-CN.md">简体中文</a> · <b>English</b></p>

# Embodied Agent Lab

Experiments in skill planning, physical verification, and learning-policy failure analysis using MuJoCo and FetchPickAndPlace-v4.

This learning project has two stages. M1 connects a text planner to scripted robot skills and a physical oracle. M2 explores state-based learned policies and records their unsuccessful closed-loop evaluation.

[![30-second stage showcase, including M1 evidence and archived M2 failure](artifacts/stage_showcase/embodied_stage_preview.gif)](artifacts/stage_showcase/embodied_stage_30s.mp4)

**[Watch the 30-second showcase](artifacts/stage_showcase/embodied_stage_30s.mp4)** · [Video sources and validation](docs/STAGE_VIDEO_SOURCES_2026-12-07.md)

The video distinguishes the historical real DeepSeek API episode, independent v2 evaluation, scripted drop failure, and M2 failure.

## Recorded outcomes

| Stage | Evidence | Scope |
| --- | --- | --- |
| M1 | A real DeepSeek API normal episode reached the physical oracle; both sides of the independent v2 normal evaluation recorded 12/12 | Observations use simulator state and skills use scripted control. The v2 evaluation triggered no recovery, so recovery benefit remains unproven. |
| M2 | Expert data, action replay, normalization, training logs, tests, and checkpoints are included | Learned policies failed closed-loop evaluation. This route was archived before deployment optimization. |

## Architecture

```mermaid
flowchart LR
    A[MuJoCo state JSON] --> B[Skill planner]
    B --> C[Schema and workspace guards]
    C --> D[Scripted skills and physics]
    D --> E[Independent physical oracle]
    E -->|Failure and remaining state| B
    E --> F[Trace, metrics, video]
```

## Run the offline demonstration

The recorded environment used native Windows, Python 3.11, and MuJoCo 3.3.7. Run from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sim-lock.txt
.\.venv\Scripts\python.exe -m scripts.run_m1 --planner rule --seed 42 --video --out artifacts/local/demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_m1.py -v
```

This demonstration uses the offline rule planner. New output goes to `artifacts/local/`.

An optional real API episode is available through `python -m scripts.secure_deepseek --out artifacts/local/deepseek`. It prompts for your own key, stores it in Windows Credential Manager, and makes paid API calls. The package contains no credentials. Model availability depends on the account and configuration.

## Source and experimental record

| Directory | Contents |
| --- | --- |
| `embodied/` | Simulation, planner contracts, guards, physical oracle, archived M2 policies |
| `scripts/` | Execution, evaluation, historical training, video editing, packaging |
| `tests/` | Unit tests, physical-loop tests, data and historical-result checks |
| `docs/` | Reports, failure analysis, video provenance, design history |
| `artifacts/` | Existing datasets, checkpoints, traces, results, and videos |

Start with the [delivery index](docs/STAGE_DELIVERY_2026-12-06.md), [M1 contract evaluation](docs/M1_CONTRACT_VALIDATION_2026-12-06.md), and [archived M2 report](docs/M2_SKILL_CONDITIONED_REPORT.md). Detailed run commands are in the [Chinese README](README.zh-CN.md).

M2 dependencies are a historical environment snapshot, including CUDA PyTorch. Full tests require that environment and the bundled checkpoints. Source packaging, privacy treatment, and licensing status are described in [GITHUB_PACKAGE.md](GITHUB_PACKAGE.md).
