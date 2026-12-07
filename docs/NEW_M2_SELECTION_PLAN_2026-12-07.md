# 新 M2：公开策略闭环复现与推理评测立项建议

日期：2026-12-07（Asia/Hong_Kong）。状态：**选型建议，待用户确认；未安装、下载权重、训练、运行策略或加速实验**。

推荐 **官方 ACT / AlohaTransferCube-v0**，唯一备选 **官方 Diffusion Policy / PushT-v0**。
SmolVLA/LIBERO 仅作候选比较，不进入本轮执行队列。首选失败最多切换一次，不滚动试模型。
旧 Fetch 简化 Transformer、历史 MLP、技能条件化模型及数据保持封存，新路线不继承其训练任务。

## 1. 已共读材料与证据边界

Codex 已读 README、STAGE_DELIVERY、EMBODIED_AI_HANDOFF、M2_INTEGRATED_TRAINING_REPORT、
M2_SKILL_CONDITIONED_REPORT，并先读 PROJECT_PLAN。五份指定文档全文和候选提纲已通过 UTF-8
传给 Ubuntu agy 既有会话，评议原文在 `artifacts/m2_selection_research/agy_response.txt`；
该内部原文不随公开仓库发布；agy 的最终评议及 Codex 采纳情况见本文末节。分工：agy 管理、拓展与止损仲裁；Codex 审查、检验与执行。

本轮只检查公开文档、源码、模型文件清单及配置；没有取回 safetensors 模型文件。
下文公开成功率不是本机结果；显存区间、耗时、工程门槛均为规划估计或预算。
Windows 可行性尚待安装与闭环验证，不能写成已兼容认证。

## 2. 候选对比

| 项目 | 首选：官方 ACT | 唯一备选：官方 Diffusion Policy | 暂不进入：SmolVLA/LIBERO |
| --- | --- | --- | --- |
| 具体任务与仿真 | 双臂方块交接 `gym_aloha/AlohaTransferCube-v0`；MuJoCo + dm-control | 二维 T 形物块推至目标 `gym_pusht/PushT-v0`；Pymunk + pygame + Shapely，非机械臂抓放 | LIBERO-Spatial，先固定 task 0；MuJoCo + robosuite / hf-libero |
| 公开训练数据 | `lerobot/aloha_sim_transfer_cube_human` | `lerobot/pusht` | `lerobot/libero`，模型卡固定数据 revision `a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4` |
| 明确 checkpoint | `lerobot/act_aloha_sim_transfer_cube_human`，80k 训练步发布权重 | `lerobot/diffusion_pusht`，175k 发布权重 | 社区 `BurgQ/smolvla-libero-bs32-100k`，100k 发布权重；不是通用 `smolvla_base` |
| 匹配接口 | 顶视 RGB 480×640 + 14D 关节状态 → 14D 关节/夹爪命令；预测100、执行100，非 Fetch 4D | RGB 96×96 + 2D agent position；2帧观测 → 2D 目标位置；horizon16、执行8 | 双相机256输入（processor缩放/填充512）+ 8D状态 + 指令 → 7D相对末端动作；预测50执行10 |
| 公开闭环证据 | 官方500回合415成功，83%；原始逐回合JSON可读 | 官方500回合65.4%，平均最大重叠0.955 | 作者自报40任务332/400=83%，Spatial76/100；单seed、每任务仅10回合，不是多seed论文复现 |
| 权重体积（不含依赖） | 旧格式206,766,560 bytes，约207MB / 197MiB；51.7M参数 | 旧格式1,050,862,408 bytes，约1.05GB / 1002MiB | 主权重约1.20GB；还须核对tokenizer/骨干外部资产，不能只按该文件估下载量 |
| 推理资源预估，batch1 | 进程CUDA占用约1–2.5GiB，整机桌面占用另计；不是实测 | 约1.5–3GiB；默认DDPM约100次去噪，显存可行不代表满足deadline | BF16约2–5GiB粗估；双图/VLM、processor和仿真共同占用风险较高，8GB尚未验证 |
| Windows主要风险 | dm-control/OpenGL、MuJoCo版本、摄像机方向、旧checkpoint格式、torch/torchvision匹配 | Pymunk必须6.x；pygame/SDL及Shapely轮子；扩散scheduler版本与随机性 | 作者在Arch Linux/Python3.12评测；robosuite、渲染后端及路径、Transformers/processor版本风险叠加，原生Windows证据不足 |
| 最小步骤 | 独立环境 → 原接口reset/step/RGB → 原权重归一化 → 10回合冒烟 → 50回合FP32 | 独立环境 → 2D环境冒烟 → 原权重/100步DDPM → 同样10+50回合 | 若单独立项：先复刻作者固定依赖与Spatial task0十个初态，再扩10任务；本轮不执行 |
| 可报告指标 | 官方成功率/最大reward、chunk预测耗时、控制延迟/频率、显存 | 成功率/最大目标重叠、完整去噪chunk耗时及单UNet耗时、控制/显存 | 按任务成功率、图文编码/flow chunk延迟、控制/显存；不能混用数据FPS和仿真Hz |
| 最可能失败 | 环境/相机/归一化偏差导致交接失败；官方成功只按接触启发式可能偏宽 | scheduler/去噪噪声或Pymunk版本漂移；去噪耗时拖慢控制 | 相机翻转、状态旋转表示、动作语义和统计量失配；Windows环境阻塞 |
| 决策 | 值得；最小模型、任务相关性高、无训练即可检验 | 值得作为唯一回退；仿真轻但模型更大、机械臂展示相关性较弱 | 暂不值得本轮推进；有匹配任务权重，仍缺低风险Windows证据 |

来源：[ACT官方模型卡](https://huggingface.co/lerobot/act_aloha_sim_transfer_cube_human)、
[Diffusion官方模型卡](https://huggingface.co/lerobot/diffusion_pusht)、
[SmolVLA社区模型卡](https://huggingface.co/BurgQ/smolvla-libero-bs32-100k)。
权重清单与旧格式配置的只读快照见 `artifacts/m2_selection_research/source_metadata.json`。
数据公开可用不表示本轮需下载训练集：闭环推理只需checkpoint、自带统计量和仿真资产。

## 3. 推荐理由和 Windows 依赖选择

ACT 同时满足任务/数据/权重对应、公开闭环记录、小权重和一次预测输出chunk，便于将网络推理与
队列取动作分开计时，也更贴近机械臂控制。选择依据不包含“正式 ACT 一定成功”的假设。
它是带视觉输入的学习策略，关节本体状态同时输入；不能称纯视觉或端到端真机部署。
只复现官方交接任务，不把权重强接到 Fetch，也不重训去适配原场景。
新 M2 与 M1 Fetch 高层规划是两个独立任务域上的互补模块，不能画成同一机械臂上已接通的上下层系统。

本机 `.venv-m2` 只读包元数据：torch 2.11.0+cu128、numpy 2.4.6、gymnasium 1.4.0、
mujoco 3.3.7；没有 torchvision、lerobot 或 onnxruntime-gpu。
最新 LeRobot 主干要求 Python>=3.12；0.3.3 支持>=3.10，但要求torch<2.8、gymnasium<1等。
因此未来使用独立 `.venv-new-m2`，不改旧环境。计划组合：Python3.11、torch2.7.1+cu128 /
torchvision0.22.1、LeRobot0.3.3、gymnasium0.29.1、numpy1.26.4、gym-aloha0.1.5、
MuJoCo3.3.7以及满足其约束的dm-control。须先用解析器核对dm-control对MuJoCo的实际约束，
记录最终解析版本；若不能解析，不强行 `--no-deps` 拼装，不升级旧环境。

使用官方特别标注的旧格式模型 revision，避免新processor格式与0.3.3混用：

- ACT：`ba73b2766f1371cdc133ca4efb97eb090d744625`。
- Diffusion备选：`84a7c23178445c6bbf7e1a884ff497017910f653`。

引用：[LeRobot0.3.3依赖](https://github.com/huggingface/lerobot/blob/v0.3.3/pyproject.toml)、
[当前主干依赖](https://github.com/huggingface/lerobot/blob/main/pyproject.toml)、
[PyTorch官方历史安装组合](https://pytorch.org/get-started/previous-versions/)、
[gym-aloha依赖](https://github.com/huggingface/gym-aloha/blob/main/pyproject.toml)、
[gym-pusht依赖](https://github.com/huggingface/gym-pusht/blob/main/pyproject.toml)。

## 4. 确认后才执行的最小闭环计划

1. **环境预检，最多45分钟。** 独立环境解析依赖和Windows wheel；不装Isaac、WSL、Docker、
   编译工具链或新训练栈。优先复用已缓存轮子；核对驱动CUDA兼容。只装所选策略/仿真所需依赖，
   不装LeRobot的all extra。一个环境reset/step/RGB，核对尺寸、通道、相机和动作语义。
2. **下载所选小checkpoint。** 只允许所选revision的config/model；旧权重内应有归一化buffer，
   加载时核对缺失/多余key及统计量有效性。加载后禁用联网，避免ResNet初始化另拉ImageNet文件；
   在构造时禁用额外骨干预下载但完整加载checkpoint，不改变已加载参数。缺统计量则停，不能用新数据重估。
   不下载训练数据、视频预览、其他checkpoint。首选下载上限250MB，备选另加1.1GB。
3. **接口/生命周期检查。** batch1；RGB转CHW/float、按原统计归一化；14D关节顺序/夹爪缩放
   遵循官方适配；每回合清动作队列。模型eval/inference_mode，VAE使用官方推理latent逻辑。
   记录缺失key、动作范围与NaN，不附加专家接管，不修改环境成功判据。
4. **冒烟10回合**，固定seed9000..9009，仅检查连续运行及有无任务进展，不据此选权重或改chunk。
   全失败时只允许一次明确接口修复（相机/统计/依赖），记录修复及失败；不调模型参数。
5. **一次基线50回合**，固定seed1000..1049、batch1、原episode上限、FP32、chunk100/执行100。
   保存50条结果、失败原因、代表性预选seed1000/1001录像、每步时间戳、动作与reward。
   官方同seed前50条为38/50（已从公开JSON只读计算），全500为415/500；报告并排比较及差异，
   不要求逐bit相同，也不把50回合当500回合精确复现。基线>=35/50才允许进入优化。
6. **优化与闭环复验**按下一节，仅一条必做FP16、一条可选ORT；使用同50 seeds，所有失败在分母内。
   不增加训练、采集或按结果更换checkpoint/seed/chunk长度。最终交付报告后结束。

未来评估命令模板（尚未执行；先下载指定revision到本地目录，CLI参数以固定版本为准）：

```powershell
.\.venv-new-m2\Scripts\python.exe -m lerobot.scripts.eval `
  --policy.path=artifacts/new_m2/checkpoints/act_official_legacy `
  --env.type=aloha --env.task=AlohaTransferCube-v0 `
  --eval.batch_size=1 --eval.n_episodes=50 --seed=1000 `
  --policy.device=cuda --policy.use_amp=false `
  --output_dir=artifacts/new_m2/act/fp32
```

官方eval用于原行为复核；采集分层时延需另加薄测量封装。不能只用该命令的汇总FPS交付。
备选沿用同计划，换pusht环境和匹配权重，固定DDPM默认100步、2帧观测和执行8步；
门槛>=25/50，且先对照其公开逐seed记录。不能改成低步数DDIM来通过原基线。

## 5. 推理优化评测矩阵

所有行采用batch1、同分辨率/权重/统计量/chunk执行规则/seed，FP32先通过闭环才开启后续行。

| 行 | 配置 | 状态/范围 | 闭环要求 |
| --- | --- | --- | --- |
| B0 | PyTorch Eager FP32；TF32状态明确记录，首基线关闭 | 必做基线 | ACT>=35/50；DP备选>=25/50 |
| B1 | Eager FP16 autocast，归一化与动作后处理保留FP32 | 唯一必做优化路径 | 同50回合；下降不超过5百分点，无NaN/动作异常 |
| B2 | ONNX Runtime CUDA EP，固定batch1/图像/chunk shape，FP32或FP16择一 | 可选，最多45分钟；只导出推理网络，队列/统计处理留Python；CUDA EP实际放置须查日志 | 导出输出误差先核验，再同50回合；纯CPU回退结果单列，不能当GPU提速 |
| B3 | torch.compile / TensorRT / INT8 | 本轮后续最小范围不做；不以装通Triton或TensorRT为里程碑 | 未来另定范围；量化不得先于成功基线 |

必报指标：

- 真正神经网络 **forward/chunk预测** p50/p95/p99：ACT计推理网络生成100步动作；
  不调用训练loss forward，不把99次队列pop算99次网络推理。DP同时计完整采样循环与单UNet调用。
  预热50次、计500次真实chunk预测，从固定rollout观测池采样；CUDA events与边界同步。
- 决策端到端时延：观测可用到新chunk可执行，含预处理、H2D、模型、反归一化/D2H；
  环境step/观测渲染耗时另报；两者组合才说明实际周期。
- 实际控制周期p50/p95/p99、动作年龄、chunk重新规划频率、deadline miss和jitter；
  ACT按50Hz/20ms目标、PushT按10Hz/100ms目标测量，最终以固定版本DT核对。
  首先离线复现，再做1个预选回合的墙钟节拍测试；离线吞吐不称真实实时控制Hz。
  同步chunk阻塞导致的deadline miss如实记录，后续不暗加异步线程改变策略。
  **重规划步与纯队列出队步各自统计延迟与deadline miss**，同时保留全回合miss和墙钟吞吐，
  防止99次快速出队稀释一次chunk生成卡顿；不能只报任意一类指标代替完整控制表现。
- 每配置成功分子/分母、Wilson95%区间、逐seed配对成功/失败转移、最大reward/重叠。
  50样本不足证明5百分点统计非劣；该阈值仅作工程放行，结论写“本批未观察到超过阈值下降”。
- 进程CUDA allocated/reserved峰值、进程与整机nvidia-smi采样总量、CPU/RAM；
  ORT另报其进程GPU占用，不能拿torch计数器代表ORT。记录共享显存与桌面基线，不能测则标未知。
- 初次加载/导出/会话创建时间另列；输出成功率—延迟—显存三元表及Pareto图。

FP16/ORT还需在同500份真实输入上报告反归一化动作MAE、max_abs_diff与逐维误差；
ACT关节和夹爪误差分开，不能用一个跨动作空间的1e-3阈值宣称导出正确。
ORT须验证CUDA provider可用且优先、profiling实际节点放置及GPU工作负载；
仅 `session.get_providers()` 列出CUDA并不能证明每个神经网络节点在GPU运行。

只有成功下降<=5百分点（50回合最多少2个成功），且决策p95至少改善10%或进程显存下降20%，
才称该优化有工程收益；否则保留负结果，回用B0。不以forward加速宣称控制Hz一定提高。
ORT Windows CUDA安装须遵循 [官方兼容说明](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)，
不将CUDA/cuDNN DLL问题变成系统级升级工程。

## 6. 预算、验收与停止条件

| 预算项 | 上限/停止规则 |
| --- | --- |
| 本轮选型 | 只读检索与文档；无GPU实验/训练/付费API |
| 后续首选总预算 | 4小时墙钟，含安装、闭环、计时、FP16、可选ORT、报告；不是4小时训练 |
| 唯一备选 | 首选环境或FP32基线失败才启用；另最多2小时；全轮总上限6小时，不借剩余时间试第三模型 |
| 专项时间 | 安装45分钟；任何阻塞连续15分钟给agy最小错误+两个折中方案，未决暂停依赖步骤；ORT最多45分钟 |
| 下载/磁盘 | 首选权重<=250MB；备选<=1.1GB；不拉训练集；环境依赖另预留最多8GB下载/12GB磁盘，优先缓存，不够则停 |
| 闭环预算 | 每路线10冒烟+50基线；通过者最多50 FP16+50 ORT+1节拍回合，共161回合；FP32失败路线止于60回合 |
| 训练与API | optimizer更新0、微调0、扩采0、DeepSeek请求0；不购买云GPU |
| 显存 | 进程准入预算ACT<=2.5GiB、DP<=3GiB；开跑前目标至少3GiB空闲。整机专用显存>=7.5GiB或OOM触发资源停止，标为主机资源不足/该配置超预算，区分背景与模型原因；不降图像尺寸改变基准 |
| 复现验收 | 原checkpoint+匹配仿真+全部50回合结果；ACT>=70% / DP>=50%；录像和遥测落盘，无专家动作接管 |
| 优化失败 | 不触发换模型；保留通过的FP32基线和负结果。两条候选都失败则本阶段停止，不接SmolVLA救场 |

若系统桌面已占用导致显存不足，不擅自关闭用户程序；记录资源不足并结束该测量。
Windows WDDM下nvidia-smi和torch allocated不能独立证明零共享显存换页；
可观测到持续共享显存增长则资源不通过，无法观测则明确标“未验证”，不宣称8GB无换页稳定运行。
P99/P50尖峰只能作为疑似资源竞争信号，不能单凭该比值诊断换页。
只允许一次有定位证据的接口/环境修正；修正后的原seed重跑全组并保留旧组，不挑回合补跑。
50回合闭环低于门槛且接口检查无明确故障，即以未复现结束该路线，不训练补救。

## 7. 风险清单

1. **原生Windows尚未实证。** 依赖元数据兼容不等于渲染/物理闭环兼容；安装与RGB预检置于权重下载前。
2. **版本漂移。** 主干新processor与旧buffer格式不同；固定代码/模型revision及最终wheel版本，不混装。
3. **归一化/动作失配。** 不能移植Fetch动作裁剪规则；ALOHA关节动作和PushT像素目标都按官方语义。
4. **成功判据偏宽。** ACT模型卡明确提示接触启发式；只称官方基准成功，不将其扩写成可靠稳定交接或真实物理部署。
5. **chunk掩盖控制开销。** ACT执行100步可能约2秒才重观测；队列出队速度不代表网络或反馈频率。首基线保持原规则，记录动作年龄。
6. **随机采样及小样本。** DP噪声seed与环境seed分开保存；50回合是工程复现而非论文全量成绩。SmolVLA的83%是社区单seed自报。
7. **精度/导出掉点。** 离线数值接近不能替代闭环；FP16/ORT每行都必须完整配对评估。
8. **性能收益可能很小。** ACT推理低频且CPU物理/渲染可能主导端到端；得出“forward更快但控制无收益”也属于有效结果。
9. **资源预算估计误差。** 预估显存不是承诺；Windows桌面、DLL和缓存下载单列，触线停止，不靠换页维持8GB宣称。

本建议不修改README/AGENTS的封存状态，不覆盖任何历史checkpoint、结果或缺项；
没有新建项目记忆。用户确认具体新范围后，才开始独立环境预检。

## 8. agy 评议与 Codex 审理结论

既有agy会话确认五份文件和提案全部读完；同意ACT首选、DP唯一备选、排除SmolVLA本轮执行，
同意先FP32闭环再FP16、可选ORT、4h+2h及15分钟阻塞上抛。原文保存于
`artifacts/m2_selection_research/agy_response.txt`，其模型事实来自Codex提供的摘要，
不将该评议称为独立外网核验或本机实验。

已采纳：明确两个独立任务域；真实rollout输入计时；重规划/队列步分报；检查ORT GPU实际命中；
显存分离进程与桌面背景，资源不足不记为策略成功率失败。

经审理作三处保留：

1. agy提议deadline miss只对重规划步计算；本文保留全回合、重规划步、出队步三个分母，
   前者反映完整控制系统，后两者定位卡顿，避免更换分母掩盖问题。
2. agy提议净少3–4个成功且动作MAE<1e-3可“有条件通过”；本文不据此放行。
   不同动作单位、误差位置及接触敏感性不能由总MAE排除，50样本也不足作该因果归因。
   继续采用净少<=2个成功的预声明工程线；超线保留为未通过/证据不足，不自动扩样或挑seed。
3. agy建议主要以进程内存硬验收；本文同时保留主机资源停止线，因4060的8GB物理限制仍成立。
   超线先归类背景/进程原因；若共享显存不可观测，诚实保留未知，不以无OOM代替无换页证据。

本次仅形成可审核方案。执行范围须等用户确认后开启；未运行本文任何评估命令。
