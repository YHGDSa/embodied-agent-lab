# Embodied Agent

最新技能条件化路线已完成单次训练与开发验收：train 0/16、validation 0/4，按裁决封存简化M2路线。
未开启unseen、未追加训练；见 [技能条件化验收报告](docs/M2_SKILL_CONDITIONED_REPORT.md)。
以下保留各历史阶段记录。

最新一体化训练补救已结束：A Transformer与B历史MLP各5000步，train均0/16、development validation均0/4。
两次训练上限已用完，未开启unseen或扩采，不进入部署基准。新训练遥测完整；历史缺项仍保留。
详见 [一体化训练验收与止损报告](docs/M2_INTEGRATED_TRAINING_REPORT.md)。以下为各历史阶段记录。

最新 M2 Pilot 已执行：20条专家轨迹、16/4划分、20/20精确动作回放、500步 State-Chunk Transformer 训练。
纯学习闭环 train 0/4、validation 0/4，暂不扩采或部署优化。训练原进程遥测存在缺项，
详见 [M2 Pilot 报告](docs/M2_PILOT_2026-12-06.md)。以下 M1 内容为此前阶段记录。

Windows 原生 MuJoCo / FetchPickAndPlace-v4；仿真真值状态输入，脚本技能执行。
M1 已完成离线物理闭环及 deepseek-flash / seed=42 的真实 API 首次闭环。
历史固定 12 seed、24 回合在线成对评测记录见
[执行记录](docs/M1_EXECUTION_2026-12-06.md)。M2 尚未启动训练。

最新 v2 验证已完成：开发 4/4、独立正常场景评测无恢复/完整恢复各 12/12，
全部首次规划成功，28 次规划请求；16 项测试通过。结果支持进入 M2 小规模采集/训练预检，
本轮未启动 M2，也没有验证恢复收益。详见
[v2 验证报告](docs/M1_CONTRACT_VALIDATION_2026-12-06.md)。

## 完整剩余规划契约 v2

`embodied/planning_contract.py` 定义 `m1-full-remaining-v2`。每次 API 响应必须提供完成任务的
完整剩余技能序列；初态示例包含完整六步。根据 holding、lift_verified、当前位姿和前次错误
恢复，由独立 Oracle 判断成功，不提供解析失败/部分计划的规则替代。
默认单回合安全入口采用 v2；历史 `evaluate_online` 显式保留 original-v1，不混用新协议。

新验证分两个阶段，均复用 Windows 已保存凭据：

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_contract --stage development
.\.venv\Scripts\python.exe -m scripts.validate_contract --stage evaluation
```

开发集为 seed=12..15、仅完整恢复，最多 12 次规划请求；完成四回合后选定版本，
独立评测为 seed=16..27、无恢复/完整恢复成对共 24 回合，最多 48 次规划请求。
只使用正常场景；固定 deepseek-flash、thinking=disabled、max_tokens=2048、600 物理步。
已完成的成功与失败均跳过；中断回合保留为失败，不补跑。不要同时启动多个进程。

产物位于 `artifacts/m1/contract_v2/development/` 和 `evaluation/`，分别保存协议全文、
逐回合计划/Trace/诊断、汇总 CSV/JSON、模型发现记录；`selected_version.json` 保存版本选择。
旧 `artifacts/m1/online_paired/` 的全部 24 回合保持原样。本轮未做提示词调参重测。

## 环境与离线入口

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-sim-lock.txt
.\.venv\Scripts\python.exe -m scripts.run_m1 --video
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.evaluate_m1
```

离线产物：`artifacts/m1/report.json`、`demo.mp4`、`evaluation/summary.json`。
离线规则/故障规划器结果不属于模型在线结果。

## 安全凭据与单回合入口

```powershell
.\.venv\Scripts\python.exe -m scripts.secure_deepseek
```

优先复用当前 Windows 用户凭据管理器中的 `Embodied_AGENT/DeepSeek`。
仅首次配置需要隐藏输入 API Key；密钥不写项目文件、日志或用户环境变量。
`--replace-key` 更换；`--forget-key` 删除；`--model` 指定账号可用模型。
`--max-tokens` 默认 2048，`--thinking enabled|disabled` 默认 disabled。
保留 `scripts.run_m1 --planner deepseek` 的进程环境变量接入路径，但不要求重复输入已保存凭据。

## 固定在线成对评测（会产生 API 费用）

在同一 Windows 用户的项目根目录执行：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_online
```

固定 deepseek-flash，seed=0..5 正常、6..11 首次 lift 后强制张爪 20 步；
每个 seed 无恢复/完整恢复各一次，共 24 回合。单次请求显式关闭推理、max_tokens=2048、
超时 45 秒；两侧同一初态、护栏、Oracle、技能与 600 步预算。
无恢复最多 1 次、完整恢复最多 3 次规划请求，全轮最多 48 次，模型发现另记。
`--max-tokens` 与 `--thinking` 可配置；已有输出目录的配置不符会拒绝混用。

默认产物目录 `artifacts/m1/online_paired/`：

- `protocol.json`：预定协议；`episode_SEED_ARM.json`：每回合 Trace 和请求诊断。
- `checkpoint_SEED_ARM.json`：请求前计数及执行进度，原子落盘。
- `summary.csv`、`summary.json`：逐回合指标及分组汇总。
- `discovery.jsonl`：独立的模型发现调用记录。
- `video_00_0/1.mp4`、`video_06_0/1.mp4`：预先选定的正常和掉落条件回合，不挑成功样本。

重复执行同一命令仅跳过已完成回合，不重跑失败。进程被强制中断后，已有 checkpoint 的回合
保留为 interrupted 失败，不重新消费请求；其余未启动回合继续。未知 usage 明确单列。
认证/余额/请求配置错误立即停止；连续 3 个回合服务错误停止并保留数据。
不要同时启动多个评测进程。

诊断包括 finish_reason、JSON 解析结果、每次请求时延、usage、推理设置和重规划原因。
`finish_reason=length` 才归类输出截断；非法 JSON 和网络错误分别记录。
不记录 API 请求头、密钥或模型 reasoning_content 原文。

API 等待时间不代表控制频率。工作空间护栏不代表完整碰撞安全认证。
在线表中掉落条件是预设物理扰动，并非模型自然输出；未执行到 lift 的回合不会触发掉落，
必须结合 `fault_injected` 指标解释。不同 seed 是同一任务的不同初态，不是不同语义任务。

历史 original-v1 在线结果：正常条件无恢复 **0/6**、完整恢复 **2/6**；掉落条件无恢复 **0/6**、
完整恢复 **1/6**。共 24 回合、47 次规划请求、14839 token。全部首次计划只含 approach，
掉落实际仅在完整恢复侧 4 回合触发，因此不能视为相等故障暴露下的恢复率比较。
完整口径、已知局限和请求诊断见执行记录；不按成功率反复调参重跑。
