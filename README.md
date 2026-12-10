<p align="right"><a href="README.zh-CN.md">简体中文</a> · <b>English</b></p>

# Embodied Agent: Planning Verification & Visuomotor Policy Inference

An embodied AI engineering and benchmarking suite running on a consumer **RTX 4060 (8 GB)** GPU. Across two independent MuJoCo environments, it evaluates (1) guarded LLM task planning with independent physical verification, and (2) closed-loop visuomotor policy reproduction with 50 Hz real-time inference profiling.

## 1. Guarded High-Level Planning & Physical Oracle (`FetchPickAndPlace-v4`)

In the single-arm tabletop environment `FetchPickAndPlace-v4`, DeepSeek consumes structured scene state JSON and outputs the remaining skill plan. Every plan passes through JSON Schema and 3D workspace guardrails before executing atomic scripted skills and undergoing independent physical oracle verification (with replanning on failure).

- **Evaluation**: Across 12 independent initial states (evaluated under both direct and recovery-enabled pipelines), the planner achieved **12/12** first-plan completion (**24/24** total runs) with **100% valid JSON** (`28/28` across dev + test) and **16/16** contract tests passing.

![High-level LLM planning and physical execution demo](docs/media/m1_deepseek.gif)

*Live DeepSeek API closed-loop simulation (`seed 42`, 135 physics steps / 5.48 s simulation time; [640×480 MP4](docs/media/m1_deepseek.mp4)).*

## 2. Visuomotor Policy Reproduction & 50 Hz Pacing Analysis (`AlohaTransferCube-v0`)

In the dual-arm `AlohaTransferCube-v0` benchmark, this module runs the official pretrained **ACT** policy end-to-end (480×640 top-view RGB + 14D joint state → 100-step action chunks, zero local training) and profiles warm inference latency against real-time closed-loop control pacing.

- **Closed-loop reproduction**: Across 50 fixed seeds (400-step horizon), both FP32 and FP16 autocast achieved **36/50 (72%)** task success with identical per-seed outcomes.

![ACT dual-arm closed-loop success rollout](docs/media/act_success.gif)

*ACT closed-loop success rollout (`seed 1001`, 4.68 s; [640×480 MP4](docs/media/act_success.mp4)).*

<details>
<summary>View failure rollout example (seed 1000, 8.00 s)</summary>

![ACT dual-arm failure rollout](docs/media/act_failure.gif)

*`seed 1000` failed to achieve lifted left-gripper contact within the 400-step horizon ([640×480 MP4](docs/media/act_failure.mp4)).*
</details>

### RTX 4060 Inference Latency vs. 50 Hz Real-Time Pacing

Benchmarking 50 warmup + 500 chunk predictions over real rollout observations on an RTX 4060 8 GB:

| Metric | FP32 (Default) | FP16 Autocast |
| --- | --- | --- |
| Closed-loop success (50 seeds) | 36/50 (72%) | 36/50 (identical per seed) |
| Network forward p95 | 9.51 ms | 8.42 ms |
| End-to-end chunk decision p95 | 11.53 ms | 10.77 ms |
| End-to-end chunk decision p99 | **11.89 ms** | 12.80 ms |
| Peak PyTorch allocated VRAM | 269.69 MiB | 276.09 MiB |

**Key systems findings:**
1. **Why FP32 stays default**: FP16 autocast keeps FP32 master weights resident, yielding only a 6.6% p95 reduction while increasing tail latency (p99 `11.89 ms → 12.80 ms`) and allocated memory slightly.
2. **Warm microbenchmarks hide closed-loop jitter**: ACT predicts a 100-step action chunk once every 100 steps and pops buffered actions for the remaining 99 steps. In a 50 Hz (20 ms period) closed-loop pacing probe (`seed 1000`, 400 steps), achieved mean rate was **47.87 Hz**: a **244 ms** cold start on step 1 and **2 of 4** replanning steps exceeded the 20 ms budget, while all 396 queue steps finished within 20 ms.

## 3. Detailed Reports & Documentation

- [Project Delivery Index](docs/DELIVERY_INDEX_2026-12-07.md)
- [Planning Contract & Oracle Validation](docs/M1_CONTRACT_VALIDATION_2026-12-06.md)
- [ACT Closed-Loop Reproduction & FP16 Profiling](docs/NEW_M2_ACT_RESULTS_2026-12-07.md)
- [Media Provenance & Archive Notes](docs/GITHUB_MEDIA_SOURCES_2026-12-07.md) · [45 s Dual-Module Summary Video](artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4)

## Scope & Notes

- Module 1 uses simulator ground-truth state JSON and scripted atomic skills to isolate planning contracts and physical oracle verification; Module 2 evaluates RGB visuomotor policy inference in simulation.
- In Module 1's clean evaluation batch, all 12/12 tasks succeeded on the first plan (replanning gain is covered separately in contract tests). GIF durations reflect simulation time rather than API network latency.
- Reported VRAM tracks PyTorch tensor allocator peak (excluding CUDA context, driver, and OpenGL overhead). Earlier 20-episode state-only imitation learning experiments on `FetchPickAndPlace-v4` are archived in [prior stage notes](docs/STAGE_DELIVERY_2026-12-06.md).
