# 具身项目接手入口

开始工作前先读 `docs/EMBODIED_AI_HANDOFF_2026-12-06.md`，再读
`docs/PROJECT_PLAN_2026-12-06.md`。后者记录已与远程 agy 对齐的选型修正。

- 远程源文件：`docs/EMBODIED_AI_HANDOFF_2026-12-06.md`
- agy 源会话：`[内部会话标识已省略]`
- 本机 RTX 4060 8GB；Windows 原生 Python 3.11；DeepSeek API。
- agy 负责架构/选型仲裁，Codex 负责核心实现、测试与真实基准。
- 单次验收：核心闭环、核心测试和指标落盘通过后推进；不添加审批或哈希冻结。
- 阻塞超过 15 分钟，带最小错误与两个折中方案交 agy 仲裁。
- 不将仿真真值观测描述为视觉感知，不将脚本策略描述为学习策略。
- 不将环境冒烟、离线规划器结果描述为 DeepSeek API 的真实闭环结果。
- `.env` 与 API 密钥不入库、不写日志。长期记忆项目 slug 未确认前不新建、不写入。

## 当前阶段：交付与封存

用户已确认本轮执行完成，简化M2路线验收失败并正式封存。不得追加原Transformer、历史MLP、
技能条件化简化路线的训练、扩采或自动切换架构，不执行旧文档中的下一轮训练Prompt。
M1正常场景真实API闭环通过，恢复收益仍未充分验证；M2数据与训练管线已验证，但学习策略
闭环未通过，不能进入部署优化。当前工作为整理现有报告、失败边界和M1展示材料，完成阶段交付。
正式ACT或其他路线须由用户另行明确范围，不继续滚动试模型。
入口见docs/STAGE_DELIVERY_2026-12-06.md；历史失败、权重、结果及旧遥测缺项全部保留。

## 新 M2 独立范围：已完成本轮执行（2026-12-07）

用户确认 docs/NEW_M2_SELECTION_PLAN_2026-12-07.md 后，已在独立 .venv-new-m2 执行官方
ACT / AlohaTransferCube-v0：有效400步协议FP32、FP16均36/50；FP16微基准决策p95改善6.6%，
显存未降，未达到工程收益门槛，保留FP32。报告 docs/NEW_M2_ACT_RESULTS_2026-12-07.md。
旧简化M2继续封存；300步封装错误组完整保留，不算有效基线。未训练、未启用DP备选、ORT。
本轮最小闭环与FP16对照已结束，不自动追加训练、异步控制、编译/量化或重复评测。

## 当前交付入口（2026-12-07 展示收口）

统一入口 docs/DELIVERY_INDEX_2026-12-07.md；双模块45秒展示位于
artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4，来源/验证见
docs/DUAL_MODULE_VIDEO_SOURCES_2026-12-07.md。只剪辑既有素材，无新实验。
旧STAGE_DELIVERY、30秒封存视频与所有失败证据保留，不用旧M2失败概括新官方ACT结果。
展示收口完成，不自动开启T1、ORT或异步优化。

GitHub展示偏好（用户2026-12-07明确）：文案交agy主写，Codex核对与落盘；
README使用“一段说明+对应动作GIF/视频”，不以45秒信息卡/PPT式整片作为首屏。
媒体在docs/media/，来源见docs/GITHUB_MEDIA_SOURCES_2026-12-07.md；旧汇总视频保留归档。
