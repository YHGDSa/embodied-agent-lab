# 具身规划核验与视觉策略评测：统一交付索引

2026-12-07。当前阶段已交付：M1正常场景真实API闭环、新M2官方ACT匹配基准复现与FP16对照。
两个模块位于独立任务域；旧简化M2学习失败路线继续封存。

**GitHub阅读入口：[README分段说明与动作动图](../README.md)**。
由agy主写文案，采用一段说明紧接一段原始动作GIF；M1、ACT成功、折叠失败各自对应，
指标使用简表。[动图与原片来源](GITHUB_MEDIA_SOURCES_2026-12-07.md)。

[45秒双模块汇总演示](../artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4)
继续保留为可选归档（静音、画内字幕），不是GitHub主阅读路径。
[汇总片来源及验证](DUAL_MODULE_VIDEO_SOURCES_2026-12-07.md)。

## 项目解决的问题

在消费级GPU和Windows环境中，将具身规划或策略输出交给物理环境检验，
并同时保留成功率、失败、时延和资源证据。离线拟合好不等于闭环控制成功，
网络更快也不等于控制节拍达标；项目通过两个模块分别检验这些边界。

```mermaid
flowchart TB
  subgraph M1["M1 · FetchPickAndPlace-v4"]
    S[仿真真值场景状态] --> P[DeepSeek 技能级规划]
    P --> G[参数与工作空间护栏]
    G --> A[脚本技能 / 物理 step]
    A --> O[独立物理 Oracle]
    O -->|核验未完成时限次重规划| P
  end
  subgraph M2["新 M2 · AlohaTransferCube-v0"]
    I[顶视 RGB + 关节状态] --> V[官方预训练 ACT]
    V --> Q[100步动作 chunk / 队列]
    Q --> E[MuJoCo step / 环境成功判据]
    E --> T[逐回合成功率与分层时延 / 显存记录]
  end
```

图中两个模块未直连。M1使用仿真真值与脚本技能；新M2使用预训练视觉动作策略，未在本机训练。

## 结果总览

| 模块 | 已有证据 | 解释边界 |
| --- | --- | --- |
| M1规划核验 | v2正常独立12初态，两恢复条件各12/12；全部首次计划完成 | 未触发恢复，不证明恢复收益；不是视觉学习控制 |
| 新M2官方ACT | 固定50 seeds，FP32/FP16各36/50，成败逐seed一致 | 按环境接触奖励定义成功；非论文全500回合复现、非稳定交接或真机泛化 |
| FP16性能对照 | 每精度50预热+500chunk；端到端p95为11.53→10.77ms，改善6.6% | 7份真实观测循环；单轮固定顺序；未达预设>=10%时延或>=20%显存收益线 |
| 资源/控制 | torch allocated峰值269.69/276.09MiB；FP32单回合节拍47.87Hz | allocated不含上下文/驱动/OpenGL；未独测共享显存换页，未证明稳定50Hz |
| 旧简化M2 | 数据/训练管线通过，学习闭环各路线失败 | 已封存；失败、无效协议与遥测缺项均保留，不追加训练 |

因此保留FP32默认。本阶段交付的是闭环验证与可信推理评测，不能概括为已实现显著部署加速。

## 按证据查阅

| 要核对的主张 | 报告 | 原始证据或素材 |
| --- | --- | --- |
| M1真实API规划到物理核验 | [M1执行记录](M1_EXECUTION_2026-12-06.md) | [seed42旧契约报告](../artifacts/m1/deepseek/report.json)、[原片](../artifacts/m1/deepseek/demo.mp4) |
| M1正常独立评测两条件各12/12 | [v2契约验证](M1_CONTRACT_VALIDATION_2026-12-06.md) | [验证汇总](../artifacts/m1/contract_v2/validation_summary.json)；没有同批全量录像 |
| ACT与任务匹配及35/50准入 | [新M2方案](NEW_M2_SELECTION_PLAN_2026-12-07.md)、[执行报告](NEW_M2_ACT_RESULTS_2026-12-07.md) | [权重来源](../artifacts/new_m2/checkpoint_source.json)、[FP32回合](../artifacts/new_m2/act/fp32/episodes.json)、[FP16回合](../artifacts/new_m2/act/fp16/episodes.json) |
| 成功率—延迟—显存对照 | [新M2结果报告](NEW_M2_ACT_RESULTS_2026-12-07.md) | [统一JSON](../artifacts/new_m2/summary.json)、[微基准](../artifacts/new_m2/act/micro/summary.json)、[对照图](../artifacts/new_m2/tradeoff.png) |
| 逐step计时与队列核验 | [运行代码](../scripts/run_new_m2_act.py) | [接口检查](../artifacts/new_m2/contract_checks.json)、[产物检查](../artifacts/new_m2/artifact_validation.json)；各配置目录保留逐seed JSONL |
| ACT成功/失败录像 | [新M2报告](NEW_M2_ACT_RESULTS_2026-12-07.md) | [预选成功seed1001](../artifacts/new_m2/act/fp32/seed_1001.mp4)、[预选失败seed1000](../artifacts/new_m2/act/fp32/seed_1000.mp4) |
| 历史封存与错误保留 | [旧阶段交付](STAGE_DELIVERY_2026-12-06.md)、[技能条件化失败报告](M2_SKILL_CONDITIONED_REPORT.md) | [300步协议错误说明](../artifacts/new_m2/protocol_correction.json)、[保留组结果](../artifacts/new_m2/act/fp32_protocol300_invalid/episodes.json) |
| agy评议与下一步取舍 | [两轮商讨](AGY_NEW_M2_REVIEW_2026-12-07.md) | 原始回复保留内部档案；此处为文字审阅摘要，不是独立实验复现 |

## 45秒演示讲稿参考

“这个项目用两套独立仿真检验具身系统。M1让DeepSeek根据仿真状态规划，脚本技能执行，
再由独立物理Oracle核验；正常独立评测两条件各12/12，但没有证明恢复收益。
新M2复现官方视觉ACT策略，固定50个seed成功36个，失败回合也完整保留。
FP16保持本批成败结果，决策p95只改善6.6%，显存未降，所以保留FP32。
我们分别记录网络推理与控制节拍，尚不声称稳定50Hz。旧简化路线按失败结果封存。”

讲稿是文字材料；成片静音，没有录制旁白。M1旧契约原片不冒充v2评测录像，视频未录入API等待。

## 交接与当前状态

代码环境版本：[新M2锁定依赖](../requirements-new-m2-lock.txt)。
既有结果只读核验可运行 `scripts/validate_new_m2_artifacts.py`；它不启动物理回合或模型推理。
训练/仿真入口保留作追溯，当前没有继续运行授权。

本次展示收口只读取现有视频和JSON，生成45秒成片、来源清单及统一入口；
未触发新API、仿真、动作回放、训练、推理、ORT、异步执行或T1优化。
旧30秒封存视频和旧阶段文档继续保留；本索引是加入新M2后的当前入口。
