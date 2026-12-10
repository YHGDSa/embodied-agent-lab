<p align="right"><b>简体中文</b> · <a href="README.md">English</a></p>

# Embodied Agent：具身规划核验与视觉策略推理评测

基于消费级 **RTX 4060（8 GB）** 构建的具身智能评测与推理剖析项目。仓库在两个独立 MuJoCo 基准上分别完成：（1）带护栏与独立物理 Oracle 核验的高层 LLM 任务规划；（2）双臂视觉动作策略（ACT）的零训练闭环复现与 50 Hz 实时控制节拍剖析。

## 1. 高层规划与物理核验（`FetchPickAndPlace-v4`）

在单臂桌面抓放环境 `FetchPickAndPlace-v4` 中，DeepSeek 读取结构化场景状态 JSON 输出完整剩余技能序列，依次通过 JSON Schema 与三维工作空间护栏校验、脚本原子技能执行、独立物理 Oracle 验收及失败重规划闭环。

- **验证结果**：在 12 个独立测试初态（无恢复 / 完整恢复两组配置）上实现 **12/12** 首次规划完成（合计 **24/24**），JSON 合法率 **100%**（开发+测试 `28/28`），**16/16** 项契约测试通过。

![高层 LLM 规划与物理执行演示](docs/media/m1_deepseek.gif)

*真实 DeepSeek API 闭环仿真演示（`seed 42`，135 物理步 / 5.48 秒仿真时长；[640×480 原片](docs/media/m1_deepseek.mp4)）。*

## 2. 视觉策略闭环复现与 50 Hz 推理剖析（`AlohaTransferCube-v0`）

在双臂环境 `AlohaTransferCube-v0` 中，直接加载官方预训练 **ACT** 权重（顶视 480×640 RGB 图像 + 14 维关节状态 → 每次预测 100 步动作块，零本地训练），系统对比热推理微基准与闭环实时节拍表现。

- **闭环复现**：在 50 个固定种子（400 步上限）上，FP32 与 FP16 autocast 均达到 **36/50（72%）** 任务成功率，且逐 seed 结果完全一致。

![ACT 双臂闭环成功演示](docs/media/act_success.gif)

*ACT 双臂闭环成功样例（`seed 1001`，4.68 秒；[640×480 原片](docs/media/act_success.mp4)）。*

<details>
<summary>展开查看失败样例（seed 1000，8.00 秒完整回合）</summary>

![ACT 双臂闭环失败样例](docs/media/act_failure.gif)

*`seed 1000` 在 400 步上限内未能完成左爪离桌接触条件（[640×480 原片](docs/media/act_failure.mp4)）。*
</details>

### RTX 4060 推理延迟与 50 Hz 控制节拍

在真实回放观测上执行 50 次预热 + 500 次 chunk 预测的性能对比：

| 指标 | FP32（默认） | FP16 Autocast |
| --- | --- | --- |
| 闭环成功率（50 seeds） | 36/50（72%） | 36/50（逐 seed 一致） |
| 网络 forward p95 | 9.51 ms | 8.42 ms |
| Chunk 决策端到端 p95 | 11.53 ms | 10.77 ms |
| Chunk 决策端到端 p99 | **11.89 ms** | 12.80 ms |
| PyTorch 显存分配峰值 | 269.69 MiB | 276.09 MiB |

**核心系统洞察：**
1. **默认保留 FP32 的原因**：FP16 autocast 仍需常驻 FP32 主权重，端到端 p95 仅缩短 6.6%，但尾延迟 p99 反而从 `11.89 ms` 升至 `12.80 ms`，因此保留 FP32 作为默认配置。
2. **微基准热延迟无法替代闭环实时节拍评测**：ACT 每 100 步执行一次网络重规划，其余 99 步从动作队列出队执行。在 50 Hz（20 ms 周期）闭环节拍探测（`seed 1000`，400 步）中，实测平均节拍为 **47.87 Hz**——首步 **244 ms** 冷启动以及 4 次重规划步中的 2 次超时（396 次出队步均在 20 ms 内完成）是掉频主因。

## 3. 实验报告与文档索引

- [项目交付总索引](docs/DELIVERY_INDEX_2026-12-07.md)
- [高层规划契约与物理核验报告](docs/M1_CONTRACT_VALIDATION_2026-12-06.md)
- [ACT 闭环复现与 FP16 推理评测](docs/NEW_M2_ACT_RESULTS_2026-12-07.md)
- [演示素材来源](docs/GITHUB_MEDIA_SOURCES_2026-12-07.md) · [45 秒双模块汇总视频](artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4)

## 适用范围与说明

- 模块 1 采用仿真结构化状态 JSON 与脚本原子技能，聚焦高层规划契约、空间护栏与独立物理 Oracle 核验；模块 2 聚焦纯仿真环境下的视觉策略推理与节拍剖析。
- 模块 1 正常测试集 12/12 首次规划即成功，重规划路径由独立契约测试覆盖；演示动图时长反映仿真物理过程，不含 API 网络等待。
- 表中显存为 PyTorch 张量分配器峰值（不含 CUDA 上下文、驱动及 OpenGL 占用）。早期基于 20 条专家轨迹的简化状态策略探索已归档于 [前序阶段记录](docs/STAGE_DELIVERY_2026-12-06.md)。
