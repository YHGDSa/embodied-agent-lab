# M1 / M2 技术选型与第一张执行单

日期：2026-12-06（Asia/Hong_Kong）。来源：远程交接文件、agy 源会话
`[内部会话标识已省略]` 两轮 CLI 对接、本机环境实测。
这是项目计划及环境验证记录，尚非 M1 / M2 交付报告。

## 已对齐的决策

agy 保持架构及止损仲裁职责，Codex 承担本机主程与基准测试。优先完成 M1，
M2 在 M1 可复现后推进。单次验收，非阻塞边界写 Known Limitations。

M1 选定 Windows 原生 `Gymnasium-Robotics / FetchPickAndPlace-v4`，物理引擎
MuJoCo 3.3.7。agy 初稿建议自建多物体 mocap 桌面，补充对接明确同意：现成
Fetch 环境通过 reset / step / RGB 后直接采用，不自建模型。

第一版限定单方块、单目标，技能执行组成多步闭环；不把不同 seed 称为不同语义任务。
不宣称该环境原生具有开抽屉、多物体分类、遮挡清除功能。先验证固定任务再扩展。

DeepSeek 默认接收 Scene State JSON，负责技能级规划和失败诊断，不进入 25Hz
底层控制周期。`scene_json` 为默认接口，`vlm_image` 为后续扩展。
原交接文件“DeepSeek 官方 API 纯文本”的描述已过时；官方当前文档说明
`deepseek-flash` 支持图像输入，agy 已确认修正。模型 ID 通过配置指定，接入时用
账号可用模型列表确认；本轮未调用付费 API。

参考：[DeepSeek Vision](https://api-docs.deepseek.com/guides/vision/)、
[JSON Output](https://api-docs.deepseek.com/guides/json_mode/)。JSON 输出仍需业务 schema 校验。

## 本机已验证

- Windows，Python 3.11.2，RTX 4060 总显存 8188 MiB。
- 首次 nvidia-smi 快照已用 3993 MiB；这是瞬时桌面负载，不是项目显存峰值。
- 未安装 WSL；当前主 Python 未安装 torch。项目独立 `.venv` 已建。
- 已安装轻量仿真依赖，主版本见 `requirements-sim.txt`，完整快照见 `requirements-sim-lock.txt`。
- `scripts/smoke_sim.py` 已通过 reset(seed=42)、30 次 step、RGB 和 MP4 导出。
- RGB 640×480；动作 4 维，观测 25 维；末端移动约 0.0964m。
- 30 步与渲染墙钟约 0.291 秒，仅为一次冒烟观测，非实时控制基准。
- 已检查末帧，机械臂/方块/目标可见。视频 `artifacts/smoke/smoke.mp4`。
- 当前进程未发现 DeepSeek 相关密钥环境变量；不代表电脑其他配置中不存在密钥。

Gymnasium-Robotics 官方未正式支持 Windows，本机验证通过的组合应保留。
参考：[安装说明](https://robotics.farama.org/content/installation/)、
[Fetch 任务定义](https://robotics.farama.org/envs/fetch/pick_and_place/)。

## M1 第一张执行单

目标：先完成一个真实抓取闭环及 RGB 录屏，再扩评测。

1. 包装环境：固定 seed、坐标系、最大控制步数；Scene State 输出物块/夹爪位置、
   夹爪占用、目标、工作空间。明确这是仿真真值状态感知。
2. 实现脚本控制技能 `approach / pick / lift / move_to_goal / release / home`。
   初期以桌面目标为主；空中目标只能按“抓住并保持”验收，不声称已放置。
   动作始终通过物理 step 执行，不用瞬移物体或伪造持物状态。
3. 实现可替换 `RulePlanner / FaultPlanner / DeepSeekPlanner`。API 请求只传场景与
   任务文本，密钥仅从环境读取，记录时延和 token usage，设置请求超时及调用上限。
4. 护栏：动作 schema、对象 ID、有限数值、工作空间、持物冲突、步数与重规划上限。
   工作空间护栏不等于完整机械臂碰撞安全认证。
5. 独立 Oracle 从仿真状态判定抓起/目标距离/释放后静止；不能信任模型报告。
   记录 `plan -> validate -> execute -> verify -> replan / done / failed`。
   技能步数上限与任务总步数明确区分，避免中途超时被当成成功。
6. 第一轮验收：单 seed 真抓取闭环、失败 Trace、核心测试、带步骤和状态叠字的视频。
   随后 20–30 个固定 seed 的成对实验：无恢复基线 vs 完整闭环；故障类型与位置
   提前固定并分组报告，保存分子/分母、失败原因、API 时延与物理结果。

初期无 Key 可完成离线闭环，但必须标记 planner=rule/fault；真实 DeepSeek 组保持
未执行状态，配置密钥后再验收。首张执行单除环境冒烟外均待实施。

## M2 同环境方案

agy 明确：ALOHA / PushT 等现成策略不能直接套用 Fetch 的 4D 动作空间。
尚未核实任何可直接使用的 Fetch ACT checkpoint。

先从已验证的 M1 脚本专家采集约 200–300 条成功轨迹（这是起始预算，不是成功
保证）；保存 RGB、状态、动作、时间戳、seed、任务条件和归一化统计。目标信息
必须提供给策略，防止相同画面对应多个未告知目标。按 episode/seed 划分训练和评测，
禁止相邻帧跨集合泄漏。

在同一 Fetch 环境训练任务专用轻量 ACT，先验证 Eager FP32 的闭环成功率，再
比较 FP16 和一个可用的 ONNX Runtime 路径；INT8 需校准与算子支持验证后才纳入。
先跑小批次显存/速度试验，训练耗时与 8GB 可行性尚未实测，不能承诺一天内训练完成。
暂不将 SmolVLA、TensorRT、Triton 编译作为首轮依赖；这些是范围选择，不是判定其
在 4060 上绝对不可运行。

显存采用实测增量与总占用双报。agy 建议项目初始预算约 2.5GiB，作为待测目标，
不把固定 CUDA 上下文开销或当前可用显存当作恒定值。不得擅自关闭桌面程序。

基准分别记录：预热后 CUDA 同步的 forward p50/p95/p99、含预处理/传输/排队的
决策时延、动作 chunk 长度及年龄、控制 deadline miss、闭环成功率、峰值显存。
仿真标称 25Hz 不等于系统实测达到 25Hz；离线快于实时不等于满足实时 deadline。
输出延迟–成功率曲线，所有优化与同一 seed、任务分布和评测预算比较。

## 回退与止损

当前原生渲染已通，不需要安装 WSL 或切换重型仿真库。若渲染封装出错，先尝试
直接 `mujoco.Renderer` 取帧。15 分钟仍阻塞时，向 agy 提交最小报错及两种折中方案。
API 无密钥时完成离线部分；M2 无匹配 checkpoint 时以同任务专家数据训练，训练
未完成则只报告工程进度，不给随机策略生成成功率背书。

## 执行进度更新（2026-12-06）

首张执行单的离线实现、抓放视频、失败恢复和 24 seed 成对评测已完成，
见 [M1 执行验收记录](M1_EXECUTION_2026-12-06.md)。真实 DeepSeek 因当前进程无密钥仍待验收，
M2 尚未开始；上文“首张执行单均待实施”为方案制定时状态。

真实 API 进度：已核对 deepseek-flash / seed=42 闭环成功（135 步，3 次请求），
包含首计划未完成与一次 JSON 解析失败后的恢复。详情见 M1 执行记录最后一节。
在线多 seed 评测仍待执行。

在线成对评测执行完成：24/24 回合，47 次规划请求；正常组无恢复 0/6、完整恢复 2/6，
掉落条件组无恢复 0/6、完整恢复 1/6。故障实际暴露不对称，详见
[M1 执行记录](M1_EXECUTION_2026-12-06.md)。本轮不再调参重跑，M2 未启动。

最新进度：完整剩余计划契约 v2 已通过独立验证，开发 4/4、独立评测两侧各 12/12，
全部首次计划成功；共 28 次规划请求。旧 online_paired 保留，未补跑。当前结果支持进入
M2 专家采集和小规模训练预检，但尚未启动训练；本轮没有验证恢复收益，不能做严格新旧因果比较。
见 [v2 验证报告](M1_CONTRACT_VALIDATION_2026-12-06.md)。

下一阶段已与Ubuntu agy源会话再次商定：进入M2 Pilot，先以自实现的状态输入
State-Chunk Transformer验证同环境数据与学习控制链路，不将其称为LeRobot ACT或视觉策略。
20条专家成功轨迹（最多30次尝试）、16/4划分、小规模训练和8回合闭环；
M1恢复专测独立列为Backlog。详见 [M2阶段执行指示](M2_STAGE_INSTRUCTIONS_2026-12-06.md)。
该裁决仅完成方案对接，尚未采集或训练。

后续状态以[M2 Pilot](M2_PILOT_2026-12-06.md)和[适配修正](M2_ADAPTER_FIX_2026-12-06.md)
为准：Pilot闭环train/validation均0/4；适配已对齐但未改善控制。已再次与agy既有会话商讨，
下一轮改为[训练补救与闭环验收一体执行](M2_INTEGRATED_NEXT_RUN.md)，不继续碎片化诊断。
当前仅执行单落盘，尚未运行该轮新训练。

## M2 Pilot 实际结果更新

2026-12-06：独立.venv-m2已建立；20次尝试取得20条专家轨迹，16/4按episode划分，
匹配渲染边界后的20条动作回放转移误差为0。State-Chunk Transformer固定500步训练已执行，
K=8/H=1纯学习闭环训练初态0/4、验证初态0/4。因序列化检查失败导致原训练过程部分遥测
未落盘，缺项如实保留，未通过重训补填。当前不支持直接扩采200–300或进入部署优化。
详见 [Pilot报告](M2_PILOT_2026-12-06.md)。M1恢复专测继续单列待办。

## 一体化训练补救执行结果

已按M2_INTEGRATED_NEXT_RUN.md完成两次训练及各16+4开发闭环。A与历史MLP回退B均5000步、
train 0/16、validation 0/4；按固定规则记录选择A，但未通过开发门槛，未启用unseen200..211。
执行合计103.289秒，训练尝试2/2；新日志/计时/显存完整，旧缺项保留。不追加第三次训练或部署矩阵。
见 [完整报告](M2_INTEGRATED_TRAINING_REPORT.md)。

技能条件化单次执行已结束：500步按预声明train阈值早停，随后完整开发验收train0/16、
validation0/4。首次失败共approach6、pick14；未进入lift及后续技能。按裁决封存简化M2路线，
不追加训练、不启用unseen。报告见[M2_SKILL_CONDITIONED_REPORT.md](M2_SKILL_CONDITIONED_REPORT.md)。

## 用户最终确认：阶段交付与正式封存

本轮执行完成，简化M2路线验收失败并正式封存。M1正常场景真实API闭环已通过，恢复收益
仍未充分验证；M2数据与训练管线已验证，学习策略闭环未通过，不能进入部署优化。
不再追加训练、扩采或自动切换架构。正式ACT及其他路线单独确定范围，不继续滚动试模型。
当前交付入口：[阶段交付索引与M1展示材料](STAGE_DELIVERY_2026-12-06.md)。
