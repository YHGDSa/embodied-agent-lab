# M2-A 执行指示：数据与训练预检

2026-12-06（Asia/Hong_Kong）。Codex 已通过 SSH 与 Ubuntu agy 源会话
`[内部会话标识已省略]` 完成两轮商讨。本文记录共识及下一张执行单，
不是训练结果；本轮没有安装 M2 依赖、采集轨迹或启动训练。

## 阶段裁决

M1 v2 的正常场景结果支持进入 M2 预检。M1 掉落/位移恢复专测和30秒展示片独立列为
Backlog，不阻塞 M2；未验证的恢复收益继续注明，历史实验不得覆盖或回填。

agy 首轮建议名为 State-ACT-Lite 的简化模型。Codex 提出不能混称 LeRobot ACT，
并补充 padding mask、数据对齐、失败留档和 K/H 区分。agy 第二轮原文确认：

> 全部同意，直接执行：
> 1. 定名 `State-Chunk Transformer`（明确非ACT/CVAE/视觉策略），padding加显式 `valid_action_mask` 屏蔽loss梯度。
> 2. 独立M2 venv且不改M1产物；seeds 100..129限30次采20成功（16训/4验），保留失败记录，存完整转移项、25Hz时间与独立RGB。
> 3. K=8与H=1分报；实报train/val各4/4（<2/4则排错不刷榜）；先过回放对齐+有限loss+闭环报告再扩采。

这里的“各4/4”指各执行并报告4个回合，不是要求成功率100%。

## 任务一：独立环境及20条 Pilot

- 使用独立 `.venv-m2`；原 `.venv` 与 M1 历史产物保留。首轮只装 PyTorch 和所需
  轻量依赖，不装 LeRobot、ONNX、TensorRT 或 WSL，不自动关闭用户桌面程序。
- 保持 FetchPickAndPlace-v4、桌面目标、4D 连续物理动作及现有脚本专家。
- 固定按 seed=100..129 尝试，每个 seed 一次，最多30次，取得20条 Oracle 成功轨迹即停。
  不能为凑成功数量换 seed 或反复重跑；不足20条报告实际数量与原因。
- 第一至第16条成功 episode 为 train，其余4条为 validation；按 episode/seed 隔离。
  validation 仅作本轮预检，不充当后续正式基准测试集。保留所有失败 seed、原因和尝试清单。
- 保存 `.npz` 数值数据及独立元数据：`obs_t`（25维）、`desired_goal_t`（3维）、
  实际传入 env.step 的 `action_t`（4维）、`obs_t+1`、terminated/truncated、episode/seed、
  步号、仿真时间（25Hz）和实际墙钟时间。动作值/坐标系/dtype明确记录。
- 在控制器实际 env.step 边界采集，避免再缩放一次；记录裁剪后实际执行的动作，
  训练标签不能用目标坐标、技能ID或下一个时刻的动作替代。
- 同步保存不带状态叠字的 RGB，可采用128×128单相机帧，记录相机与缩放配置。
  RGB暂不参与模型训练，为后续视觉路线留接口。
- 用独立物理 Oracle 筛选成功；另外记录末端到home的距离，避免把仅放置成功当成
  完整撤离核验。旧报告仍按其原有 Oracle 解释，不修改历史成功率。
- 用保存动作在同 seed 重置环境回放，核对转移对齐和终态（保存误差/容差），不能瞬移
  物体或让脚本专家在回放中修复学习动作。先抽查，再按20条小规模全量核对。

## 任务二：State-Chunk Transformer 预检

- 纯 PyTorch 实现2–3层轻量确定性 Transformer，输入 `[observation, desired_goal]`
  共28维，输出未来 K=8 个4D动作。无视觉编码器、无CVAE；不是完整ACT复现。
- 归一化统计仅用 train，标准差下限1e-6；明确动作归一化/反归一化与裁剪顺序。
- 轨迹尾部不足K时可以padding，但必须使用 `valid_action_mask` 排除补齐动作的loss。
  计算损失分母也只含有效动作。不同episode不得串接动作chunk。
- 先做单batch forward/backward、有限梯度与短过拟合验证，目标loss较初始下降80%；
  最多200次优化步，如未达到记录并诊断，不无限重训。该目标不代表闭环成功。
- 主预检固定500次训练步，记录训练随机seed、超参、loss曲线、耗时与checkpoint；
  validation 不参与更新或归一化。保存加载后的输出一致性需核对。
- 测量 PyTorch CUDA allocated/reserved 峰值、nvidia-smi 总占用及训练前占用。
  agy建议 allocated 峰值低于约1.5GiB作为预检目标；不能视为已经验证，
  也不能将进程allocated等同于整机显存。禁止靠共享显存换页宣称部署达标。

## 任务三：8回合纯学习策略闭环

- 预先选择成功train序列前4个 seed及4个validation seed，各执行一次并保留所有结果。
- K=8为预测长度，H=1为实际执行长度：每个控制步取第一个预测动作，下一步重新观测。
  本轮不加异步队列、不扫描多个chunk参数、不让规则专家接管或补救。
- 报告train和validation各自成功数/4、终态距离、失败原因、控制步数及动作饱和情况。
  小样本结果不是正式泛化结论，不把train原初态成功率称为独立测试成绩。
- 训练初态至少2/4成功是诊断目标；低于此数检查对齐/归一化/模型拟合等，不反复刷回合。
  达到该目标也不能单独证明这些环节完全正确。
- 分开记录预热后同步 forward、含预处理的策略耗时和 env.step 墙钟耗时；25Hz为仿真步长，
  不等于实测实时部署频率。8个闭环回合样本不足以支撑稳定P99结论。

## 完成、后续与止损

产物建议位于 `artifacts/m2/pilot/`：尝试清单、episode数据、split、回放核对报告、
训练配置/统计/checkpoint、loss曲线、GPU预检、8回合闭环报告与短视频。
代码入口可以拆为 `collect_m2_pilot`、`train_m2_pilot`、`evaluate_m2_pilot`，具体文件组织由主程决定。
新增与数据对齐、padding mask、episode隔离和统计隔离相关的核心测试。
交付 `docs/M2_PILOT_2026-12-06.md`，所有缺项及失败如实写明。

本轮止于 Pilot。数据回放、有限loss、显存预检和闭环结果支持后，下一张执行单再扩采
200–300条并训练正式基线；不得仅凭loss下降直接进入量化优化。
视觉LeRobot ACT与FP32/FP16/ONNX部署对照仍为后续路线，尚未实现。

若CUDA或内存阻塞，agy授权以小于0.5M参数的三层MLP动作分块模型作数据管线回退，
可CPU运行，需标明不同模型/设备，不能当作GPU Transformer已验收。
依赖/环境阻塞超过15分钟时，提交最小错误与两个折中方案给agy，不迁移整个M1环境。

LeRobot当前文档要求Python>=3.12，与现有M1 Python3.11不同；未来接入时在独立环境
核对版本/兼容性。参考：[安装文档](https://huggingface.co/docs/lerobot/installation)、
[ACT文档](https://huggingface.co/docs/lerobot/act)。本轮状态策略预检避免依赖该整套安装。

本次报告上传被自动审批拒绝，未向远程上传本地报告；两轮商讨通过用户明确授权的简短
agy对话完成。本文及本地讨论提纲只保存在本项目，不写入长期记忆。

## 下一轮可直接使用的 Prompt

请先读取 AGENTS.md、docs/M1_CONTRACT_VALIDATION_2026-12-06.md 和
docs/M2_STAGE_INSTRUCTIONS_2026-12-06.md。按已与agy确认的任务一至三实施 M2 Pilot，
完成独立环境、最多30次专家采集取得20条成功轨迹、数据回放核对、状态动作分块模型短训、
8回合闭环与报告。保留全部失败，不改变历史M1结果。无需DeepSeek规划请求，不读取或输出
API密钥。明确模型是State-Chunk Transformer而非LeRobot ACT或视觉策略。
遵守本文的数据划分、padding mask、K/H、预算及止损边界；本轮不扩采200–300条或做量化矩阵。

## 执行后更新

本执行单已实际执行，原文“尚未启动”属于制定时状态。采集/回放、500步训练和8回合闭环
见 [M2 Pilot结果](M2_PILOT_2026-12-06.md)。闭环两组均0/4，训练遥测缺项已注明；不自动扩采或优化。
