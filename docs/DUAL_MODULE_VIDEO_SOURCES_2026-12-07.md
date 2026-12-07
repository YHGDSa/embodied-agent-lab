# 45秒双模块展示：来源与媒体验证

2026-12-07。仅离线媒体剪辑，无新增仿真、API、策略推理或训练。

[成片](../artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4) ·
[机器清单](../artifacts/dual_module_showcase/manifest.json) ·
[剪辑脚本](../scripts/build_dual_module_showcase.py)

成片45.00秒、1125帧、25fps、1120×720信息画布，H.264/yuv420p、faststart、静音、画内字幕。
原录像640×480按原像素完整嵌入，不裁切或放大。ACT源为50fps，按同一时间轴抽取偶数帧至25fps，
不改变动作播放速度；视频展示的是仿真时间，不是推理墙钟速度。

| 成片区间（半开） | 素材及处理 | 证据与边界 |
| --- | --- | --- |
| 0–3秒，帧0–74 | 双模块总览静态卡 | M1 Fetch、新M2 ALOHA独立；旧简化M2封存 |
| 3–9秒，帧75–224 | [真实API旧契约原片](../artifacts/m1/deepseek/demo.mp4)，137帧@25fps=5.48秒，原速后尾帧停留0.52秒 | [report.json](../artifacts/m1/deepseek/report.json)：seed42、3次请求、135物理步、成功。仿真真值+脚本技能；非v2，API等待未录入 |
| 9–15秒，帧225–374 | v2独立统计卡，无同批动作视频 | [validation_summary.json](../artifacts/m1/contract_v2/validation_summary.json)：两侧各12/12，entered_recovery均0；不能声称恢复收益 |
| 15–21秒，帧375–524 | [ACT FP32 seed1001原片](../artifacts/new_m2/act/fp32/seed_1001.mp4)，234帧@50fps=4.68秒，抽样至25fps原速后停留1.32秒 | 预选成功回合，非按成绩挑片；[episodes.json](../artifacts/new_m2/act/fp32/episodes.json)记录success=true，234步；只按环境接触判据成功 |
| 21–29秒，帧525–724 | [ACT FP32 seed1000原片](../artifacts/new_m2/act/fp32/seed_1000.mp4)，400帧@50fps=8秒，抽样至25fps原速播放 | 预选失败回合，400步上限、max_reward1、success=false；完整保留，失败未排出分母 |
| 29–39秒，帧725–974 | FP32/FP16指标卡，无重演动作 | [summary.json](../artifacts/new_m2/summary.json)：各36/50；微基准端到端p95 11.53/10.77ms，torch allocated269.7/276.1MiB，收益未达门槛；单回合47.87Hz不证稳定50Hz |
| 39–45秒，帧975–1124 | 能力与边界总结卡 | M1正常闭环通过但恢复未充分验证；新M2已复现、默认FP32；旧简化M2失败继续封存 |

所有尾帧停留在画内标记；素材内原始叠字保留。静态指标卡不伪装为实验录像。
新M2录像从执行时预选seed1000/1001取用；50个seed完整记录在原目录，未只交成功片。

媒体验证：FFmpeg全片解码无错误；再次顺序解码计1125帧；尺寸、时长与帧率均通过。
已检查总览及编码后M1、ACT、失败、指标和结尾关键帧，字幕未裁切、统计口径可读。
合成前后核对指定源视频与证据JSON的内容摘要一致，旧30秒视频也未改动；
清单保存在manifest。这是本次文件写入边界核对，不是新增审批或冻结流程。

源报告：[新M2执行报告](NEW_M2_ACT_RESULTS_2026-12-07.md)、
[M1 v2验证](M1_CONTRACT_VALIDATION_2026-12-06.md)、
[旧阶段交付](STAGE_DELIVERY_2026-12-06.md)。
