# M2 一体化训练补救与闭环验收报告

2026-12-06，按M2_INTEGRATED_NEXT_RUN.md执行。结论：**本轮工程门槛未通过，按两次训练上限止损**。
A和B均已跑完训练及全部开发闭环，不把中间loss通过当作交付。不进行第三次训练，不启用unseen，
不进入FP32/FP16部署基准或自动切官方ACT。旧M1、Pilot、diagnosis_v1、adapter_fix_v1均保留。

## 实现与固定协议

新增embodied/m2_integrated.py与scripts/run_m2_integrated.py；使用既有.venv-m2，不增加模型依赖。
共享归一化保持原训练算术：28维float64特征先减原float32均值、除原float32标准差，再转float32。
原16条train100..115、4条validation116..119及原统计量不变。validation只作开发决策，不称独立测试。
本轮没有DeepSeek请求，也没有读取密钥。学习闭环没有专家接管或物体瞬移。

A使用原270468参数State-Chunk Transformer，28维状态目标，K=8/H=1，从seed0重新训练。
损失为原归一化动作空间0.7*首动作L1+0.3*未来7步masked L1，每部分以自身有效动作数×4作分母，
未来无有效动作时该项为0；padding无梯度，chunk不跨episode。
AdamW lr0.001、batch128、cosine、梯度裁剪1；每250步检查全部train首动作MAE及16个
专家lift阶段首步z误差，仅当两者分别<0.03/<0.12才早停。未根据validation挑checkpoint或改超参。

A的train成功0/16，按固定优先级启用唯一B分支：历史输入MLP，89632参数，3个Linear层，
60→256→256→32，ReLU，输出8×4。输入当前28维、前一28维、前一实际动作4维；
首步复制当前状态/目标、前动作置原始零。当前/前状态均按共享统计归一化，前动作使用
原动作统计归一化；episode边界重置，rollout历史只来自真实过去观测和实际裁剪执行动作。
B同样seed0、原16条数据、原统计、同损失及优化配置，最多5000步。它同时改变模型和历史输入，
不是历史输入的单因素消融。A未达到12/16，因此扩采分支不满足条件，未采seed300..449。

## 训练结果及遥测

| 尝试 | 训练步 | 首动作raw MAE | lift首步z MAE | 未来raw MAE | 同步优化秒 | 含train检查墙钟秒 | 数据准备秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A Transformer | 5000 | 0.014070 | 0.718489 | 0.052629 | 25.482 | 26.975 | 1.323 |
| B History MLP | 5000 | 0.017326 | 0.718032 | 0.035576 | 9.052 | 10.108 | 0.123 |

两次均因lift门槛未满足而到达5000步上限，没有提前达标。全train第一动作平均误差较低，
但16个lift首步z误差仍接近专家命令0.72，说明全局平均不能代替阶段转折处的控制核验。
此结果不能证明原均匀MSE、当前L1或历史长度是唯一根因；本轮同时改变损失与训练预算。

| 尝试 | CUDA allocated峰值MiB | reserved峰值MiB | 更新前整机采样MiB | 整机最大采样MiB | 保存加载输出误差 |
| --- | --- | --- | --- | --- | --- |
| A | 42.465 | 60 | 4595 | 4802 | 0 |
| B | 23.768 | 50 | 4643 | 4647 | 0 |

CUDA峰值为该尝试训练/核对进程观测，可能包含加载核对的额外模型，不冒充整机占用。
整机值来自独立nvidia-smi子进程约0.5秒采样，采样最大不保证捕获真正瞬时峰值；低于8188MiB
物理容量，但没有独立共享显存换页测量，不据此给部署通过背书。B基线包含仍保留的A模型及桌面负载。

每个optimizer步loss追加loss.jsonl，两次各5000行；每50步持久化资源状态和train指标，
GPU采样独立追加gpu_samples.jsonl，finally保存已有遥测。训练计时使用CUDA同步，区分
优化本身、train检查/记录墙钟与数据准备；保存日志在checkpoint加载验证前完成。
本轮新遥测完整，原Pilot丢失的计时/显存/loss缺项仍保留，没有重跑旧模型补填。

## 开发闭环结果：每个seed每候选仅一次

统一render后step边界、600步上限、H=1重新观测、独立物理Oracle+home距离<2cm。

| 尝试 | 集合 | 成功/回合 | 总控制步 | 回合墙钟合计秒 | 失败 |
| --- | --- | --- | --- | --- | --- |
| A | train100..115 | 0/16 | 9600 | 28.464 | 16次never_lifted |
| A | validation116..119 | 0/4 | 2400 | 7.256 | 4次never_lifted |
| B | train100..115 | 0/16 | 9600 | 23.110 | 16次never_lifted |
| B | validation116..119 | 0/4 | 2400 | 6.122 | 4次never_lifted |

40个回合全部保留，未补跑挑成绩。逐seed JSON/CSV记录目标距离、home距离、动作饱和率、
墙钟时间及forward序列。回合墙钟包含渲染等开销，不等于实时部署控制频率。
两个模型在本轮预算内均没有通过曾抬升6cm的物理核验，不把接触方块、loss下降称为任务成功。
各候选预选train100及validation116录屏，共4段；不是选成功样本拼片。

## 最终选模及盲测边界

按固定优先级比较train成功数、validation成功数、再train首动作误差。A/B前两项均为0，
A首动作MAE更低，故记录选择A作为本轮候选；这不是通过验收的可部署模型。
选择在任何unseen结果之前完成；因开发门槛失败，**unseen200..211的H=1/H=4均未执行**。
因此没有新测试集成功率，也没有根据unseen扩采、回选H或返回训练。
开发门槛不满足时没有启动测试前历史使用审计；未来若启用该集合仍必须先核对历史使用。

## 预算账本及止损

- 训练尝试2/2：A 5000步、B 5000步，共10000次optimizer更新，没有重启或第三次训练。
- 从首次优化前的保守计时起，训练、闭环及过程记录合计103.289秒（约1.72分钟），上限1200秒。
- 新专家采集0次，扩采分支未开启；开发完整回合40个，unseen完整回合0个。
- 无环境/权限阻塞，无训练数值发散或新遥测缺失；本轮结束原因是两次尝试均未通过开发门槛，
  而非20分钟耗尽。剩余预算不构成追加第三次训练的许可。

止损结论：**不进入部署基准，不继续本轮轻量路线刷完整任务成绩**。现有数据证明在这两种
配置中全局平均拟合与lift转折控制存在严重脱节；一帧历史MLP也未解决，并不等于证明所有
历史输入或Transformer路线无效。后续应由agy另行裁决阶段/时序建模或正式ACT路线；本轮不
额外安装、训练或启动新的诊断执行单。M1恢复专测继续单列待办。

## 测试、运行及产物

6项相关测试通过：首动作/未来分母和mask梯度、history不跨episode、训练/rollout首步历史一致、
MLP参数上限及checkpoint加载一致性、所有20条共享预处理回归、新训练日志/遥测/固定划分/
原统计量一致和未开启unseen的产物检查。没有机械重跑旧M1/Pilot物理结果。

```powershell
.\.venv-m2\Scripts\python.exe -m unittest tests.test_m2_integrated tests.test_m2_adapter_fix -v
.\.venv-m2\Scripts\python.exe -m scripts.run_m2_integrated
```

已有run.json时训练入口拒绝自动重启；后一条为本轮原执行命令，不建议重复训练。

artifacts/m2/integrated_v1/：

- run.json、budget_start.json、budget.json、selection.json、conclusion.json、summary.json。
- A/与B_history/：config/statistics/checkpoint、5000行loss、20次train指标检查、完整遥测和GPU采样。
- training_curve.png：每步训练曲线及train首/未来动作误差；train_H1/validation_H1.json/csv和逐seed报告。
- train_100_H1.mp4、validation_116_H1.mp4分别在两个候选目录中；A/train_100_final.png已核查。

候选checkpoint均为新独立文件，未覆盖Pilot权重和任何历史结果。最终工程准入为失败，报告及
预算内的所有执行已完成，没有待批准步骤或待后台任务。
