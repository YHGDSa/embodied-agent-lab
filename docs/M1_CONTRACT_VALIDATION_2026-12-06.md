# M1 完整剩余计划契约验证

2026-12-06。此为独立于历史 online_paired 的新实验；历史 24 回合未覆盖、未补跑。

## 契约及实现

新增 `embodied/planning_contract.py`，版本 `m1-full-remaining-v2`。每次响应必须返回从当前
场景完成任务所需的完整剩余技能序列。初态 JSON 示例含 approach、pick、lift、move_to_goal、
release、home 六步；说明 holding 表示当前持物，lift_verified 表示本回合曾经核验过抬升，
不能代替当前持物或高度。根据当前位姿及 previous_error 恢复；最终由独立 Oracle 判定。

提示词分别说明已抓住未抬升、已抬升持物、掉落后空爪的处理依据。业务 schema、护栏、
Oracle、物理技能保持原样；既不引入单技能滚动规划，也不在部分计划或解析失败时替换成规则。
保留 original-v1 为显式历史版本；默认安全入口使用 v2，历史评测入口明确使用 original-v1。
完整实际系统消息保存在各阶段 protocol.json，场景和错误信息保存在逐回合 Trace/诊断。

## 开发与独立评测协议

- 开发：seed=12..15，仅正常场景、完整恢复，4 回合；每回合最多 3 次规划请求，共最多 12 次。
- 开发结束选择 v2，未修改或追加版本，选择理由存于 selected_version.json。
- 评测：未参与开发的 seed=16..27，仅正常场景，无恢复/完整恢复成对共 24 回合。
- 固定 deepseek-flash、thinking=disabled、max_tokens=2048、请求超时 45 秒、物理预算 600 步。
- 两侧相同初态、schema、护栏、Oracle、技能、提示词及请求参数；仅恢复开关和请求上限不同。
- 无恢复最多 1 次、完整恢复最多 3 次，评测最多 48 次；开发加评测总上限 60 次，发现请求另记。
- 每回合新 planner；请求前持久化计数；失败/中断不补跑，已有结果跳过。认证/余额错误立即停止，
  连续 3 回合服务失败停止。没有新增审批、哈希冻结或全量录屏。

## 离线测试

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_contract tests.test_contract_study tests.test_api tests.test_online tests.test_m1.Guards -v
```

16 项通过。新增测试捕获实际发送 API 的消息，覆盖初态、持物未抬升、已抬升持物、掉落后空爪，
确认初态示例完整、场景/错误未被改写；部分计划仍由终态 Oracle 判失败，非法 JSON 不替换。
并验证开发/评测集合不重叠、版本选择及阶段前置条件、独立 planner、调用上限、完成后跳过。
此处场景消息测试使用离线构造输入和模拟响应，不是线上故障恢复能力的实测结果。
未重复历史 24 回合或旧 seed=42 物理验收。

## 复现入口与产物

```powershell
.\.venv\Scripts\python.exe -m scripts.validate_contract --stage development
.\.venv\Scripts\python.exe -m scripts.validate_contract --stage evaluation
```

复用 Windows 凭据管理器，无需重新输入密钥。已完成目录重复执行仅跳过，不能用其补跑挑结果。

- `artifacts/m1/contract_v2/development/`：4 份 episode 报告、检查点、协议、汇总 CSV/JSON、模型发现记账。
- `artifacts/m1/contract_v2/evaluation/`：24 份 episode 报告、检查点、协议、汇总 CSV/JSON、模型发现记账。
- `artifacts/m1/contract_v2/selected_version.json`：开发后版本选择和理由。

所有自然计划保存在 Trace 中；本轮没有使用规则规划器替代线上输出，也没有故障注入。
API 等待时间单独统计，不表述为控制频率或本地模型 forward 延迟。
新旧 seed 不同，且小样本并非随机分派的提示词消融，不能把两轮差异解释为严格因果提升。

## 实际结果与阶段结论

开发阶段按四个预定 seed 各执行一次，保留 v2，没有提示词修改或追加开发回合。
随后选定版本并启动独立评测，评测开始后没有改提示词、请求参数或物理预算。

| 集合/恢复 | 回合 | 首次计划成功 | 最终成功 | 进入恢复回合 | 追加恢复请求 | 物理步数 | 规划API等待秒 | token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 开发 12..15 / 完整 | 4 | 4/4 | 4/4 | 0 | 0 | 534 | 20.168 | 2878 |
| 评测 16..27 / 无 | 12 | 12/12 | 12/12 | 0 | 0 | 1602 | 106.482 | 8634 |
| 评测 16..27 / 完整 | 12 | 12/12 | 12/12 | 0 | 0 | 1602 | 85.201 | 8634 |

首次计划动作序列分布：

- 开发集 4/4：approach → pick → lift → move_to_goal → release → home。
- 独立评测 24/24：相同完整六步（两侧分别 12/12）；没有仅 approach 的首次计划。

开发请求 4/12、评测请求 24/48，合计 28/60；token 合计 20146，规划 API 等待合计
211.851 秒，物理控制合计 3738 步。模型发现另有 2 次（开发 4.762 秒、评测 7.627 秒），
不计入规划调用数。未知 usage 调用 0。全部 28 次 finish_reason=stop、parse_result=valid_json，
失败原因分布为空；没有截断、非法 JSON、服务/认证/余额错误或物理核验失败。

已核对独立评测全部 12 对初态一致，全部请求使用同一 v2 和固定参数。两阶段已完成目录
各再次执行一次跳过检查，均输出 Stage already recorded，没有调用模型发现或规划 API。
累计复盘在 `artifacts/m1/contract_v2/validation_summary.json`；阶段汇总在各自 summary.json/csv。

结论：**支持进入 M2 的同环境专家采集、小规模训练与显存/速度预检**。完整计划契约在这批
正常初态上实现了单次真实规划到物理 Oracle 的稳定闭环。此次没有触发重规划，故不能根据
两侧同为 12/12 推断恢复模块收益、故障恢复成功率或必要性；恢复状态提示的线上效果仍未
经过本轮专门验证。初态范围有限，单方块、桌面目标、仿真真值和脚本技能的边界继续保留。

历史 online_paired 结果仍在原目录，没有覆盖或补跑。新旧 seed 不同且不是严格提示词消融，
不能宣称从历史成绩到本轮成绩的差异全由提示词造成，也不能将这批结果外推为真实机器人、
视觉输入或学习策略成功率。M2 的学习成功率、8GB 训练可行性和推理性能尚无实测；本轮没有
采集新训练集或启动 M2 训练。当前执行单无未完成/阻塞事项，按单次验收结束。
