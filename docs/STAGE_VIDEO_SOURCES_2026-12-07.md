# 阶段展示成片：来源与验收

2026-12-07（Asia/Hong_Kong）。仅处理归档素材，没有调用 DeepSeek API、启动仿真、
重放专家轨迹、训练/修改模型或运行实验评测。

[播放成片](../artifacts/stage_showcase/embodied_stage_30s.mp4) ·
[机器可读剪辑清单与媒体验证](../artifacts/stage_showcase/manifest.json) ·
[剪辑脚本](../scripts/build_stage_showcase.py)

30.00 秒，750 帧，25fps，H.264/yuv420p MP4，静音、画内字幕，启用 faststart。
1120×720 为信息画布；三段原录像均为 640×480，以 1:1 像素完整嵌入，无裁切、无插值放大。
原片均按 1.0 倍速顺序播放，不添加物理动作；尾帧停留均在画内明确标注。

## 分镜与来源

以下为半开时间区间；帧号从 0 起计，表内结束帧为包含端点。

| 成片时间 / 帧 | 类型与来源 | 源范围及处理 | 实验及证据边界 |
| --- | --- | --- | --- |
| 0.00–8.00 秒 / 0–199 | 真实 API 历史契约原片：[deepseek/demo.mp4](../artifacts/m1/deepseek/demo.mp4) | 源 0.00–5.48 秒，137 帧，640×480@25fps；原速完整播放后停留 63 帧（2.52 秒） | seed42、original-v1；第3次请求后成功，135物理步；[report.json](../artifacts/m1/deepseek/report.json) 含原始 Trace 与3次 API usage。非v2录像，不含API等待时长，不能声称实时；仿真真值输入、脚本技能执行，非视觉/学习控制 |
| 8.00–17.00 秒 / 200–424 | v2 归档统计卡：[validation_summary.json](../artifacts/m1/contract_v2/validation_summary.json) | 根据原 JSON 排版为静态数据卡，225帧；无实验录像，无原视频分辨率 | evaluation.groups 两侧各12/12、entered_recovery均0；seed16–27共12个初态、24回合，单机械臂。开发4/4，总规划28/60，等待总计211.851秒。恢复未触发，不证明收益；非新旧协议严格因果对照 |
| 17.00–21.00 秒 / 425–524 | 离线规则掉落失败：[drop_failure.mp4](../artifacts/m1/drop_failure.mp4) | 源 0.00–3.08 秒，77帧，640×480@25fps；原速完整播放后停留23帧（0.92秒） | [drop_failure.json](../artifacts/m1/drop_failure.json)：seed42、planner=rule、recovery=false、drop_after_lift、success=false。待验证边界示意，非DeepSeek线上恢复实测，非学习策略，非v2 |
| 21.00–25.36 秒 / 525–633 | M2 简化学习策略失败：[train_100_H1.mp4](../artifacts/m2/skill_conditioned_v1/train_100_H1.mp4) | 源 0.00–4.36 秒，109帧，640×480@25fps；原速完整播放，无尾帧延长 | [单回合记录](../artifacts/m2/skill_conditioned_v1/train_100_H1.json)：train seed100、H1/K8、approach完成、pick超时，109步，无专家接管。该路线[汇总](../artifacts/m2/skill_conditioned_v1/summary.json)为train0/16、val0/4；非端到端ACT/CVAE/视觉策略 |
| 25.36–30.00 秒 / 634–749 | 阶段封存总结卡 | 116帧，文档与归档数据排版，无实验录像 | [最终验收报告](M2_SKILL_CONDITIONED_REPORT.md)、[阶段交付](STAGE_DELIVERY_2026-12-06.md)。结尾标明“M2学习闭环未通过”“已封存，未进入部署优化”；恢复收益未充分验证、未进入unseen、无量化/编译加速成果、旧Pilot遥测缺项保留 |

M2画内“20条数据、2630帧对齐”来自[适配修正报告](M2_ADAPTER_FIX_2026-12-06.md)，
只说明历史数据/预处理检查，不把该检查解释为学习控制通过或所有实现问题已排除。
首次失败在approach/pick，后续技能未进入，不将后续阶段写为测得0%能力，也不预设唯一根因。
v2数据卡的请求和等待总数包含开发与独立评测，成功率两栏仅为独立评测。
API等待总计由JSON两阶段各组 api_wait_seconds 相加后保留三位小数，未用视频长度估计。

## agy 总指挥指令

已通过SSH续接既有 agy 源会话 `[内部会话标识已省略]`，将用户指定的
README、阶段交付、agy阶段评议、M1契约验证四份文档全文发送供共读，
请求原文保存在[本次任务简报](AGY_VIDEO_BRIEF_2026-12-07.txt)。
agy回复确认四份文档全部通读，正式拍板五段式30.00秒/750帧结构。

执行其主要指令：三类素材持续标签；规则失败定位为待验证边界；旧协议不冒充v2；
仿真真值与脚本执行明确；未触发恢复不称收益已证；M2失败封存；1:1像素、原速、硬字幕；
直接单次合成交付、不再追加审批或启动下一阶段。Codex负责证据审查、剪辑执行及媒体debug。
agy未直接逐帧观看本地视频，不将其文字拍板描述为独立媒体播放审计。

## 验收记录

- FFmpeg完整解码成片至空输出成功，无解码错误；imageio再次顺序解码，确认为750帧、30.00秒、25fps。
- 已检查五段成片画面：类别、实验来源、分母与边界可读；尾帧停留明确标记；最后一段为M2封存结论。
- 输入视频三段分别137、77、109帧，全部顺序读取，无调速；仿真画面粘贴尺寸640×480。
- 合成前后比对 `artifacts/m1`、`artifacts/m2` 下451份历史文件的SHA-256，全部一致。
  清单保存在manifest.json；这只是文件未改动验证，不是额外审批或冻结流程。
- 只新增展示目录、纯媒体剪辑脚本、来源说明/沟通记录并更新入口；没有运行实验、改权重或补填缺失结果。

本轮收口，不启动下一阶段。


## GitHub 首页 GIF 预览

2026-12-07 从现有 30 秒 MP4 转换为 840×540、8fps、循环 GIF，完整保留五段顺序和画内说明。GIF 使用 128 色调色板，约 30 秒；只做媒体转换。原 MP4 仍提供完整分辨率和 25fps 播放。
