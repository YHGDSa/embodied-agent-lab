# M1 执行与验收记录

日期：2026-12-06。Windows 原生 Python 3.11、MuJoCo 3.3.7、FetchPickAndPlace-v4。
状态来自仿真真值，技能为脚本物理控制；不是视觉感知或学习策略。M2 未启动。

## 已有验收（本轮未重跑）

离线 rule / seed=42 真实抓放成功，134 步。离线固定 24 seed 成对实验：正常组两侧 8/8；
非法对象和掉落组，无恢复均 0/8、完整恢复均 8/8，详见 `artifacts/m1/evaluation/`。

真实 deepseek-flash / seed=42 首次闭环成功，135 步，终态距目标约 4.57mm。
3 次请求时延 14.082、8.462、16.177 秒，总 token 2445。先发生计划未完成，再发生
JSON 解析失败，第三次完成任务。历史报告没有 finish_reason，不能将该次 JSON 失败归因
为 token 耗尽。历史记录在 `artifacts/m1/deepseek/report.json`，本轮没有覆盖。

## 本轮代码与诊断

`embodied/m1.py` 的 DeepSeekPlanner 增加可配置 max_tokens 和显式 thinking 参数，
每次请求记录 finish_reason、parse_result、时延、usage、重规划原因、请求配置、是否收到
reasoning_content（不存原文）。length 单列为 output_truncated；非法 JSON、无效响应、
网络错误和 HTTP 状态分别诊断；schema/物理核验结果保留在 Trace。请求前计数并持久化，
异常请求同样占用预算，不做底层自动重试。

官方当前说明默认启用推理、高 effort；旧版没有显式指定。本轮显式使用 disabled，
47 次响应均未携带 reasoning_content。不能把该配置的成功率直接与旧 seed=42 比较。
参考：[Thinking Mode](https://api-docs.deepseek.com/guides/thinking_mode/)、
[Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)。

安全入口 `scripts/secure_deepseek.py` 保留凭据管理器和隐藏输入，并增加 token/推理配置选项。
评测复用 `embodied.credentials.load`，未要求重新输入、未输出密钥。

## 在线固定协议

入口 `scripts/evaluate_online.py`；seed=0..11，每个 seed 先无恢复、再完整恢复，共 24 回合。
seed=0..5 正常；6..11 在首次执行 lift 后，强制张爪 20 个物理控制步，沿用原故障机制。
两侧相同初态、技能、护栏、Oracle、600 步预算和单次 API 配置，仅改变恢复开关及请求上限。
已核对全部 12 对初始 Scene JSON 一致。

固定模型 deepseek-flash，max_tokens=2048、thinking=disabled、单请求超时 45 秒。
无恢复最多 1 次、完整恢复最多 3 次规划请求，全轮上限 48。每回合新建 planner。
保留原提示词（m1-original-v1）；实验期间未改提示词、调参或补跑挑选结果。
模型发现独立记账，不计入规划请求。

预先选 seed=0、6 两侧录屏，共 4 段；不做全量录屏或按成功与否挑选录像。
请求前计数、每次 Trace 更新保存 checkpoint，回合结束原子保存 JSON。重复运行跳过已有
成功与失败；被杀进程的 checkpoint 转成 interrupted 失败，不重新请求该回合。
认证/余额/配置错误立即停止，连续 3 个回合服务错误停止；本轮未触发停止条件。

## 实际在线结果

24/24 回合已落盘，规划请求 47/48；模型发现 1 次，另耗时 4.742 秒。

| 条件 | 恢复 | 成功 | 首次计划成功 | 进入恢复/其中成功 | 物理步数总计 | 规划请求 | API等待秒 | token总数 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 正常 0..5 | 无 | 0/6 | 0/6 | 0/0 | 84 | 6 | 29.806 | 1834 |
| 正常 0..5 | 完整 | 2/6 | 0/6 | 6/2 | 332 | 17 | 109.119 | 5378 |
| 掉落条件 6..11 | 无 | 0/6 | 0/6 | 0/0 | 83 | 6 | 35.215 | 1835 |
| 掉落条件 6..11 | 完整 | 1/6 | 0/6 | 6/1 | 465 | 18 | 116.065 | 5792 |

无恢复总成功 0/12，完整恢复 3/12；首次计划成功 0/24。完整恢复的 12 回合均进入重规划，
其中 3 回合最终成功。共 964 个物理控制步；47 次规划请求等待合计 290.205 秒，
usage 合计 14839 token（prompt 13787，completion 1052）；未知 usage 调用数 0。
API 等待时间不是控制频率，也不是本地模型 forward 延迟。

请求诊断：47/47 finish_reason=stop、47/47 valid_json，没有输出截断、非法 JSON、网络错误
或 HTTP 错误。因此本轮不能把失败归因于 token 上限或 JSON 兼容问题。
终态失败 21 回合：18 回合 terminal physical verification failed，3 回合 lift 物理核验失败。
成功 seed：正常组完整恢复 seed=2、3；掉落组完整恢复 seed=11。

## 结果解释与局限

24 个回合首次计划都仅输出 approach。提示词中的 JSON 示例恰好只含 approach，存在示例
锚定风险；运行器将未完成任务的部分计划判为终态未达并消耗一次恢复机会。两者可能共同
影响成绩；当前实验没有隔离其因果贡献，不能把成绩当成模型能力上限。本轮按协议保留
原提示词与全部失败，没有修提示词后在同一评测集重跑。

掉落条件实际暴露不对称：无恢复侧 0/6 到达 lift；完整恢复侧 4/6 触发掉落（seed=6、7、9、11），
其中仅 seed=11 成功。seed=6、7、9 到第三次计划才执行 lift，掉落后请求预算已耗尽；
seed=11 第二次计划触发掉落，第三次重新抓放成功。另两回合在抬升前即失败。
所以 0/6 对 1/6 是预设扰动条件下的端到端结果，不能宣称在相等故障暴露下比较了掉落恢复率。
强制张爪来自评测机制，不是模型自然输出；正常动作计划来自真实 DeepSeek 响应。

同一单方块任务的 12 个随机初态不是 12 种语义任务。API 非确定性、固定调用顺序、小样本、
关闭推理和有限请求预算均限制外推。护栏不构成完整碰撞安全认证。
录像为短仿真步骤视频，不包含真实 API 等待时长；seed=0、6 的预选录像均为失败回合，
其中 seed=6 完整恢复侧包含真实掉落。没有另行重放生成成功视频，也没有新增 API 调用。

## 测试与产物

本轮执行：

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_api tests.test_online tests.test_m1.Guards -v
```

12 项通过，覆盖响应诊断、请求配置、调用预算、网络/HTTP 错误脱敏、认证失败不重试、
成对协议、新建 planner、汇总口径、完成/中断结果跳过、配置不一致拒绝及原护栏。
未重跑已通过的单 seed 抓放和离线 24 seed 物理实验。

复现/断点续跑命令（当前目录全部完成，实际再次执行已验证不会请求 API）：

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_online
```

产物目录 `artifacts/m1/online_paired/`：

- `protocol.json`：预定配置；`episode_00_0.json` 至 `episode_11_1.json`：24 份原始回合报告及 Trace。
- `checkpoint_*.json`：执行检查点；`discovery.jsonl`：单独模型发现记账。
- `summary.csv` / `summary.json`：逐回合明细和分组指标；`diagnostics_summary.json`：请求/故障暴露核对。
- `video_00_0.mp4`、`video_00_1.mp4`：正常条件两侧预选录像。
- `video_06_0.mp4`、`video_06_1.mp4`：掉落条件两侧预选录像；后者已核查末帧为 FAILED。

本轮执行单已完成，没有遗留认证/环境阻塞。M2 未启动。若未来修正部分计划处理或提示词，
应作为另一次明确的实验，保留本轮结果，不覆盖或回填本轮成功率。

## 最新：完整剩余规划契约 v2 独立验证

此前各节为历史 online_paired 记录，旧 24 回合原样保留。本轮修正“返回完整剩余计划”契约，
新增版本 `m1-full-remaining-v2`，保留 schema/护栏/Oracle，无解析失败或部分计划的规则替代。

开发 seed=12..15：4/4 首次规划和最终成功；确定 v2 后，独立 seed=16..27 成对评测：
无恢复 12/12、完整恢复 12/12，均首次规划成功。首次计划全部为完整六步，共 28 次规划请求，
未追加开发回合、未调参补跑。16 项相关测试通过。两阶段分别落盘，旧实验没有覆盖。

本轮结果支持进入 M2 的专家采集和小规模训练/资源预检；本轮不启动 M2。没有发生重规划，
不能据此证明故障恢复能力；新旧 seed 不同，不能把差异解读为严格因果提升。
详见 [完整契约验证报告](M1_CONTRACT_VALIDATION_2026-12-06.md)，包含协议、动作分布、
失败原因、请求时延/usage、局限、产物和复现命令。
