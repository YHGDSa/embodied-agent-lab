<p align="right"><b>简体中文</b> · <a href="README.md">English</a></p>

# Embodied Agent：具身规划核验与视觉策略推理评测

本项目基于 Windows 原生与 RTX 4060（8GB），在两个独立 MuJoCo 基准上分别完成高层任务规划的物理核验，以及预训练视觉动作策略的闭环复现与推理节拍剖析。

## 1. 高层规划与物理核验（FetchPickAndPlace-v4）

在单臂抓放环境 FetchPickAndPlace-v4 中，DeepSeek 读取仿真真值状态 JSON 输出完整剩余技能序列，经参数与空间护栏校验后由脚本技能执行物理步，再经独立物理判据验收。在 v2 契约的 12 个独立正常初态上，无恢复与完整恢复两条件均首次规划 12/12 完成，全程未触发重规划，该组未验证恢复收益。

![M1 规划与物理执行演示](docs/media/m1_deepseek.gif)

*图注：seed 42 真实 API 闭环仿真动作（5.48 秒，135 物理步 / 137 录像帧，[640×480 原片](docs/media/m1_deepseek.mp4)）。采自早期 v1 契约（第 3 次请求后完成），非 v2 同批录像；API 等待时间未录入，动图时长仅反映仿真动作过程。*

## 2. 视觉策略闭环复现与推理剖析（AlohaTransferCube-v0）

在独立双臂环境 AlohaTransferCube-v0 中，直接加载官方 ACT 预训练权重，输入顶视 480×640 相机图像与 14 维关节状态，单次预测并执行 100 步动作块，本机零训练。在 400 步上限、50 个固定种子下，FP32 与 FP16 autocast 均完成 36/50。

![ACT 闭环成功样例](docs/media/act_success.gif)

*图注：预选 seed 1001 闭环成功回合（4.68 秒，[640×480 原片](docs/media/act_success.mp4)）。成功按环境原生 reward=4 判据（左爪接触方块且方块离桌）统计；动图按原仿真帧时长循环播放，仅展示动作轨迹，不作为稳定交接或真机结果。*

<details>
<summary>展开查看预选失败样例（seed 1000，8.00 秒完整回合）</summary>

![ACT 闭环失败样例](docs/media/act_failure.gif)

*预选 seed 1000 在 400 步上限内未达成左爪离桌接触条件（[640×480 原片](docs/media/act_failure.mp4)）。*
</details>

### RTX 4060 推理性能与控制节拍

在固定 7 份真实重规划观测缓存上，按 FP32 后 FP16 的单轮顺序各执行 50 次预热与 500 次真实 chunk 预测（闭环成功率基于 seed 1000..1049 配对运行）：

| 指标 | FP32 | FP16 autocast |
| --- | --- | --- |
| 闭环成功率 | 36/50 | 36/50（逐 seed 一致） |
| 网络 forward p95 | 9.51 ms | 8.42 ms |
| Chunk 决策端到端 p95 | 11.53 ms | 10.77 ms |
| torch allocated 峰值 | 269.69 MiB | 276.09 MiB |

FP16 autocast 保留了 FP32 主权重，端到端 p95 仅缩短 6.6%，且端到端 p99 由 11.89 ms 升至 12.80 ms（表中显存仅统计 PyTorch 张量分配器峰值，未涵盖 CUDA 上下文、驱动与 OpenGL），未达预设替换收益门槛，因此保留 FP32 作为默认配置。

在闭环控制中，仿真环境每步生成新观测，但 ACT 每 100 步动作才使用当前新观测执行一次网络预测以生成新 chunk；其余 99 步直接从动作队列取值而无需重新运行网络 forward（当前评测封装在出队步仍包含图像预处理与上卡拷贝）。在单回合含冷启动的 50 Hz（20 ms 周期）节拍探测（seed 1000，400 步）中，实测平均节拍为 47.87 Hz：首步工作耗时 244 ms，4 次重规划步中有 2 次超过 20 ms，396 次出队步均在 20 ms 内完成，说明微基准热推理耗时与闭环实时节拍需分开评估。

## 3. 文档与历史归档

- 核心实验报告：[交付总索引](docs/DELIVERY_INDEX_2026-12-07.md) ｜ [M1 规划契约独立验证](docs/M1_CONTRACT_VALIDATION_2026-12-06.md) ｜ [ACT 闭环复现与 FP16 评测](docs/NEW_M2_ACT_RESULTS_2026-12-07.md)
- 评议与素材溯源：[架构与证据审查记录](docs/AGY_NEW_M2_REVIEW_2026-12-07.md) ｜ [演示动图与原片来源表](docs/GITHUB_MEDIA_SOURCES_2026-12-07.md)
- 历史归档与备用视频：[前序阶段交付说明](docs/STAGE_DELIVERY_2026-12-06.md) ｜ [45 秒双模块汇总视频（可选归档）](artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4)

早期在 FetchPickAndPlace-v4 上探索的 20 条专家轨迹简化状态模型（Transformer、历史 MLP 与技能条件化路线）已走通数据回放与预处理对齐校验，因闭环控制未通过已按预算封存，完整记录保留于前序阶段文档供对照。
