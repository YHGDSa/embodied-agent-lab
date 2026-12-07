<p align="right"><b>简体中文</b> · <a href="README.md">English</a></p>

# Embodied Agent Lab · 具身智能规划与控制实验

学习与实验项目，阶段交付已封存。M1 研究技能级规划与物理核验，M2 保留学习策略闭环失败的记录。

[![30 秒阶段演示，含 M1 证据与 M2 失败边界](artifacts/stage_showcase/embodied_stage_preview.gif)](artifacts/stage_showcase/embodied_stage_30s.mp4)

**阶段展示成片：[播放 30 秒视频](artifacts/stage_showcase/embodied_stage_30s.mp4)**（静音、画内字幕）。
依次标明真实 DeepSeek API 旧契约录像、v2 独立评测数据卡、规则掉落失败与 M2 学习失败；
v2 未触发恢复，不证明恢复收益。结尾明确 M2 学习闭环未通过、已封存、未进入部署优化。
原片 640×480 按原像素嵌入信息画布；[逐段素材来源与验证记录](docs/STAGE_VIDEO_SOURCES_2026-12-07.md)。

| 阶段 | 已验证 | 尚未通过/边界 |
| --- | --- | --- |
| M1 | 正常场景真实 DeepSeek API 到物理 Oracle 闭环；v2独立正常场景两侧各12/12 | 恢复收益未充分验证；仿真真值状态、脚本技能，不是视觉或学习控制 |
| M2 | 专家数据、动作回放、归一化、训练/日志及测试管线 | 学习策略闭环失败，不能进入部署优化 |

不再追加原 Transformer、历史 MLP或技能条件化简化路线训练，不扩采、不自动切换架构。
正式 ACT 或其他路线须另行确定范围；不继续滚动试模型。历史产物、失败和遥测缺项均保留。

阶段交付从 [交付索引与展示说明](docs/STAGE_DELIVERY_2026-12-06.md) 开始，包含报告、
失败边界、M1原视频、展示讲稿及未完成项。

关键报告：

- [M1真实闭环与历史评测](docs/M1_EXECUTION_2026-12-06.md)
- [M1完整规划契约独立验证](docs/M1_CONTRACT_VALIDATION_2026-12-06.md)
- [M2 Pilot与原训练遥测缺项](docs/M2_PILOT_2026-12-06.md)
- [M2固定权重诊断](docs/M2_DIAGNOSIS_2026-12-06.md) / [适配修正对照](docs/M2_ADAPTER_FIX_2026-12-06.md)
- [M2两次训练止损](docs/M2_INTEGRATED_TRAINING_REPORT.md)
- [技能条件化单次验收与封存](docs/M2_SKILL_CONDITIONED_REPORT.md)

[历史说明与运行命令](README_HISTORY_2026-12-06.md)仅供追溯，不是当前训练授权或待执行清单。
新阶段以用户另行确定的范围为准。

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
.\.venv\Scripts\python.exe -m pip install -r requirements-sim-lock.txt
.\.venv\Scripts\python.exe -m scripts.run_m1 --planner rule --seed 42 --video --out artifacts/local/demo
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_m1.py -v
```

此入口是规则规划器离线演示，不调用 DeepSeek，不代表学习策略结果。
输出写入 `artifacts/local/`，保留包内历史实验记录。

### 可选的真实 API 单回合

```powershell
.\.venv\Scripts\python.exe -m scripts.secure_deepseek --out artifacts/local/deepseek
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

