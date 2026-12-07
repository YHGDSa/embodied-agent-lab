<p align="right"><a href="README.zh-CN.md">简体中文</a> · <b>English</b></p>

# Embodied Agent: Planning Verification & Visuomotor Policy Inference

Built on native Windows with an RTX 4060 (8 GB), this repository evaluates two independent MuJoCo benchmarks: physical verification of high-level LLM task planning, and closed-loop reproduction plus inference pacing profiling of a pretrained visuomotor policy.

## 1. High-Level Planning & Physical Verification (FetchPickAndPlace-v4)

In the single-arm tabletop environment FetchPickAndPlace-v4, DeepSeek reads simulator ground-truth state JSON and emits the complete remaining skill sequence. Plans pass through parameter and workspace guardrails, execute via scripted atomic skills, and are verified against an independent physical criterion. Across 12 independent normal initial states under the v2 contract, both the no-recovery and full-recovery conditions succeeded 12/12 on the first plan with zero replanning triggered, so recovery gain is not evaluated by this batch.

![M1 planning and physical execution demo](docs/media/m1_deepseek.gif)

*Caption: Seed 42 live-API closed-loop simulation motion (5.48 s, 135 physics steps / 137 recorded frames, [640×480 raw MP4](docs/media/m1_deepseek.mp4)). Recorded under the earlier v1 contract (completed after the 3rd request) rather than the v2 evaluation batch; API wait time is not recorded in the clip, and playback duration reflects simulation motion only.*

## 2. Visuomotor Policy Reproduction & Inference Profiling (AlohaTransferCube-v0)

In the independent dual-arm environment AlohaTransferCube-v0, we load the official pretrained ACT checkpoint directly, taking top-view 480×640 RGB camera images and 14D joint states to predict and execute 100-step action chunks with zero local training. Under the 400-step limit across 50 fixed seeds, both FP32 and FP16 autocast completed 36/50 (72%).

![ACT closed-loop success example](docs/media/act_success.gif)

*Caption: Pre-selected seed 1001 closed-loop success episode (4.68 s, [640×480 raw MP4](docs/media/act_success.mp4)). The 36/50 (72%) success count follows the environment's native reward=4 contact criterion (left gripper contacting the cube while lifted off the table); the GIF loops at native simulation frame duration to show motion trajectories and does not represent stable mid-air handover or real-robot results.*

<details>
<summary>View pre-selected failure example (seed 1000, full 8.00 s episode)</summary>

![ACT closed-loop failure example](docs/media/act_failure.gif)

*Pre-selected seed 1000 did not reach the left-gripper lifted contact condition within the 400-step limit ([640×480 raw MP4](docs/media/act_failure.mp4)).*
</details>

### RTX 4060 Inference Performance & Control Pacing

Cycling through 7 cached replanning observations from real rollouts, a single sequential pass (FP32 followed by FP16) ran 50 warmup iterations and 500 real chunk predictions per precision (closed-loop outcomes paired across seeds 1000..1049):

| Metric | FP32 | FP16 autocast |
| --- | --- | --- |
| Closed-loop success | 36/50 | 36/50 (identical per seed) |
| Network forward p95 | 9.51 ms | 8.42 ms |
| End-to-end chunk decision p95 | 11.53 ms | 10.77 ms |
| Peak torch allocated memory | 269.69 MiB | 276.09 MiB |

FP16 autocast keeps FP32 master weights resident, preserves this batch's per-seed outcomes, shortens end-to-end p95 by only 6.6%, and raises end-to-end p99 from 11.89 ms to 12.80 ms (reported memory tracks the PyTorch tensor allocator peak only, excluding CUDA context, driver, and OpenGL overhead). Because it does not meet the preset replacement benefit threshold, FP32 remains the default configuration.

During closed-loop control, the simulator produces a fresh observation every step, whereas ACT uses the current observation to run a network prediction only once every 100 action steps to generate a new chunk; the remaining 99 steps draw buffered actions from the queue without re-running network forward (the current evaluation wrapper still performs image preprocessing and host-to-device copy on queue steps). In a single cold-start 50 Hz (20 ms period) paced probe (seed 1000, 400 steps), achieved mean pacing was 47.87 Hz: the first step took 244 ms, 2 of 4 replanning steps exceeded 20 ms, and all 396 queue steps completed within 20 ms, showing why warm microbenchmark latency and closed-loop real-time pacing must be evaluated separately.

## 3. Documentation & Historical Archive

- Core reports: [Delivery Index](docs/DELIVERY_INDEX_2026-12-07.md) | [M1 Planning Contract Validation](docs/M1_CONTRACT_VALIDATION_2026-12-06.md) | [ACT Reproduction & FP16 Benchmark](docs/NEW_M2_ACT_RESULTS_2026-12-07.md)
- Reviews & media provenance: [Architecture & Evidence Review](docs/AGY_NEW_M2_REVIEW_2026-12-07.md) | [Demo GIF & Raw Video Sources](docs/GITHUB_MEDIA_SOURCES_2026-12-07.md)
- Historical archive & optional summary clip: [Prior Stage Delivery Notes](docs/STAGE_DELIVERY_2026-12-06.md) | [45 s Dual-Module Summary Video (Archive)](artifacts/dual_module_showcase/embodied_dual_modules_45s.mp4)

Earlier 20-episode simplified state-policy explorations on FetchPickAndPlace-v4 (Transformer, history MLP, and skill-conditioned variants) passed data replay and preprocessing alignment checks, failed closed-loop qualification, and were sealed under budget with full records preserved in the prior stage notes for comparison.
