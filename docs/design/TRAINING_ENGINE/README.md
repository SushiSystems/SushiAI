# Training engine

**Status:** Open — phases 5, 7-14 to be verified
**About:** How SushiAI trains a model: its optimizers, rate schedules, parameter groups, gradient accumulation, weight averaging, update gate and the life of a training run.
**Modules:** modules/core/optim, modules/layers/train, applications/programs

## Problem

SushiAI already compiles a training step once and replays it with zero steady-state allocations, fused AdamW and SGD kernels, global-norm gradient clipping, and dynamic loss scaling. Six limits keep real runs behind modern deep-learning practice:

1. `Optim::RateSchedule` (`modules/core/optim/include/SushiAI/optim/rate_schedule.hpp`) is a closed `std::variant<StepSchedule, CosineSchedule>` visited in `applications/programs/source/training_program.cpp`. Adding Warmup-Stable-Decay (WSD), OneCycle, or linear schedules edits three files across two layers.
2. `Optim::ParameterSlot` carries only `bool decays`, blocking per-group learning rates, layer-wise learning-rate decay (LLRD), width-invariant muP scaling, and matrix/vector hybrid optimizers such as Muon and MuSGD (backlog B-39).
3. `Optim::LossScaler` checks non-finite counts per parameter (`loss_scaler.hpp`, backlog B-108). One overflowed gradient freezes only its own slot while other layers step.
4. `Config::TrainSpec` and `TrainingSetup::make` expose neither `MixedPrecisionPolicy`, `LossScaler`, `FusionOptions`, nor rematerialisation in `train.json`.
5. Single-machine runs have no gradient accumulation (`MicroBatchStep`), no weight EMA or SWA, no loss-spike protection, and no validation, early-stopping, best-checkpoint, or structured metric logging hooks; `trainer_run.cpp` prints straight to `std::cout`.
6. No host-side command reports parameter counts, exact `MemoryPlan` arena bytes, or fusion declines before launching a GPU run.

## Solution

Rulings made on 2026-12-19. The owner placed the design topics, fixed execution mode as **inline**, and delegated the interface, schema, and sequencing rulings to the engineer:

| Subject | Ruling |
| --- | --- |
| Execution mode | Inline: phases run in hierarchy order inside one session. Phases 1 to 5 share one build and one test run; a later phase is written and syntax-checked, and waits for the owner's next build |
| Release scoping | Wave 0 stabilization (CI/TSan blockers B-223, B-224, whole-step overflow gate B-108, v7 config exposure) precedes numbered post-freeze minor releases |
| `RateSchedule` seam | Replace `std::variant<StepSchedule, CosineSchedule>` with an abstract `Optim::RateSchedule` interface and an explicit `K_SCHEDULE_REGISTRY` table |
| Parameter groups | Extend `Optim::ParameterSlot` additively (`group_id`, `original_shape`). Role, prefix, LLRD, and muP assignment live in `modules/layers/train`, never in `core/optim` |
| Hybrid optimizers | Compose matrix and vector optimizers behind `Optim::CompositeOptimizer final : public Optimizer`, keeping `TrainingStep` dependent on one `Optimizer` interface. MuSGD is the exception ruled on 2026-12-20 below |
| Weight EMA and SWA | Implement `Optim::WeightEMA` as a `Graph::StepRecorder` plugged into `TrainingStepOptions::after_update`, gated by the whole-step overflow flag |
| Config schema | Bump `K_TRAIN_VERSION` to 7 in `modules/core/config` (keeping versions 1 to 6 readable). Complex sections stay opaque `Config::Value` trees in `core/config` and parse in their owning modules |
| Sibling ordering | Every phase runs on the SushiBLAS and SushiRuntime tags `cli/sushistack.deps.toml` pins, with no sibling change; BF16 (B-109) lands via [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md) once SushiBLAS tags it |
| Module ownership | This topic owns `modules/core/optim`, `modules/layers/train` and `applications/programs`. The reader of the training file is `modules/core/config`, which [MODEL_IMPORT](../MODEL_IMPORT/README.md) owns, and the fused update kernels are in `modules/core/device_kernels`, which [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) owns; a change there keeps that topic's rules. `<SushiAI/profile/profile.hpp>` never enters a public header ([PROFILING](../PROFILING/README.md)) |

Rulings made on 2026-12-20 by the engineer. The owner asked that this topic hold training only, that every topic own the modules its subject lives in, and that obsolete phases be withdrawn or revised:

| Subject | Ruling |
| --- | --- |
| Scope | Training only. QK-Clip rescales attention weights from the logits a model reports, so it is a phase of [LANGUAGE](../LANGUAGE/README.md). Stochastic weight rounding is a property of a low-precision update kernel and waits with BF16 in [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) |
| Phase size | Phases 5 and 6 of 2026-12-19 each named more than ten units under one criterion. Each is now one unit of work with one criterion, and the rest are phases 7 to 14 |
| MuSGD | One optimizer, as its reference is one: `Optim::MuSGD` moves a parameter of rank 2 or more, with at least two rows and two columns, along the orthogonalised momentum and then applies SGD to every parameter. It is built from two units a later `"muon"` row reuses, `Optim::NewtonSchulz` and `Optim::MuonDirection` |
| Muon scale | `sqrt(max(1, rows / columns))`, read from the last two extents of the layer's weight as the reference reads them. In the channel-last layout that is 1 for a square convolution window and `out_features / in_features` for a `Linear` |
| Parity oracle | No second, unfused update path. Each optimizer's test compares the fused kernel with a double-precision host reference written apart from it |
| Scalar layouts | The tuple an update kernel reads is declared once, in `optim_kernels.hpp` (`AdamWScalar`, `SGDScalar`, `MuonScalar`, `LionScalar`); the optimizer and its kernel both name it |
| 8-bit AdamW | Withdrawn. Lion keeps one buffer and Adafactor a factored second moment, which reach the memory target without block-wise quantisation kernels |
| Mid-epoch loader cursor | Withdrawn. A run checkpoint already records the epoch and the batch, `EpochPlan::first_batch` restarts there, and an epoch's order is a function of the seed and the epoch |
| Background checkpoint writer | Withdrawn until a measured write time shows a step waiting on the disk. `committed_file.cpp` already writes a checkpoint to a temporary name and renames it |

## Literature review

- **Muon, Moonlight, Polar Express, and MuonClip / QK-Clip** (Jordan et al., 2024; Liu et al., 2025; Amsel et al., 2025; Moonshot AI / Kimi K2, 2025): Nesterov momentum orthogonalized via per-iteration minimax-optimal Polar Express polynomials (replacing static Newton-Schulz coefficients for higher FP16/BF16 precision), scaled by Moonlight update-RMS alignment ($0.2 \sqrt{\max(m, n)}$) with weight decay, and stabilized against attention MaxLogit explosion by per-head **QK-Clip** ($\gamma_h = \min(1, \tau / S_{\max}^h)$).
- **ADOPT** (Taniguchi et al., NeurIPS 2024) and **SOAP** (Vyas et al., ICLR 2025): ADOPT removes the current gradient from Adam's second-moment denominator to guarantee optimal $O(1/\sqrt{T})$ convergence for any $\beta_2$ with zero extra memory; SOAP runs Adam inside slowly refreshed Kronecker preconditioner eigenbases for near-second-order convergence without Shampoo's step cost.
- **Lion** (Chen et al., 2023), **Adafactor** (Shazeer & Stern, 2018), and **8-bit block-wise AdamW** (Dettmers et al., 2022): cut optimizer state memory for 6 to 12 GB GPUs via single-buffer sign updates, $O(m + n)$ factored second moments, or 256-element block quantization.
- **Schedule-Free AdamW / SGD** (Defazio et al., 2024): iterate interpolation removing stopping-horizon dependence when total steps are unknown.
- **Cautious Weight Decay (`CWD`)** (arXiv:2510.12402, 2025), **Cautious update masking** (Liang et al., 2024), and **Adaptive Gradient Clipping (`AGC`)** (Brock et al., 2021): CWD applies weight decay only where parameter and update signs align ($\mathbb{I}(u_t \odot x_t \ge 0)$, zero extra launches or reductions); cautious masking filters discordant updates; AGC bounds per-unit gradient-to-weight norms.
- **SAM / ASAM** (Foret et al., 2021; Kwon et al., 2021) and **Gradient Centralization** (Yong et al., 2020): scale-invariant sharpness-aware weight perturbation and zero-memory fan-in gradient centering improving generalization on small and medium datasets.
- **WSD** (Hu et al., 2024), **OneCycle** (Smith & Topin, 2019), and **SGDR** (Loshchilov & Hutter, 2017): modern learning-rate schedules supporting continual cooldown runs and fast convergence. `ReduceLROnPlateau` is set aside as an implicit schedule because mutating LR from noisy batch metrics breaks fixed-iteration determinism unless triggered strictly at validation boundaries.
- **Model Soup / SWA** (Izmailov et al., 2018; Wortsman et al., 2022) and **Loss Spike Rollback** (Chowdhery et al., 2022; Dubey et al., 2024): weight averaging and automated spike detection for long unattended runs.
- **Optax composable gradient transforms, LARS / LAMB, and Prodigy** (You et al., 2017/2020; Mishchenko & Defazio, ICML 2024): modeling gradient hygiene (`ZeroNaNs`, `ClipByValue`, `ClipByGlobalNorm`, `ClipByBlockRMS`, `AGC`, `GradientCentralization`, and layer-wise `TrustRatio` for LARS/LAMB) as a composable `GradientTransformChain` avoids duplicating flags across optimizers; Prodigy estimates distance to solution $D$ automatically for LR-sweep-free runs.
- **Ultralytics warmup & batch-size scaling, Orbax async checkpointing, and Grain/StatefulDataLoader mid-epoch resume**: per-group warmup starting points (`warmup_bias_lr`), momentum warmup (`warmup_momentum`), nominal-batch-size (`nbs`) weight-decay/LR scaling, pinned-host asynchronous checkpoint flushing with `SIGINT`/`SIGTERM` emergency saves, and exact mid-epoch loader cursor restoration.

## Design

Two companion pages hold the complete interface specifications, kernel contracts, JSON v7 schema, and SOLID/layering checks:

- [OPTIMIZERS_AND_SCHEDULES.md](OPTIMIZERS_AND_SCHEDULES.md): open `RateSchedule` interface and registry, `ParameterGroup`, weight-decay schedules, and `Train::ParameterGroupAssigner` (Role, Prefix, LLRD, muP), `CompositeOptimizer`, Muon (Polar Express + Moonlight RMS), MuSGD (B-39), ADOPT, SOAP, Lion, Adafactor, Schedule-Free, SAM/ASAM, Cautious Weight Decay (`CWD`), Cautious masking, Gradient Centralization, and AGC.
- [LIFECYCLE_AND_STABILITY.md](LIFECYCLE_AND_STABILITY.md): whole-step overflow gate (B-108), two-plan `MicroBatchStep` gradient accumulation, `WeightEMA` / SWA / Model Soup, `train.json` version 7, the loss-spike guard, `ValidationRunner`, `EarlyStopping`, the checkpoint policy, `MetricSink`s, and `sa inspect`.

### Module and include boundaries

Every new unit keeps SushiAI's acyclic tier DAG (`core` < `layers` < domains) intact:

| Module | Owns in this design | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `core/config` | `K_TRAIN_VERSION = 7`, primitive keys (`grad_accum_steps`), opaque `Config::Value` holders | `dtype`, `failure`, `shape`, `seam` | `optim`, `nn`, `train`, `io`, `nlohmann` in headers |
| `core/optim` | `RateSchedule`, schedules, `ParameterGroup`, `GradientTransformChain`, `CompositeOptimizer`, optimizers (`Muon`/`MuSGD`/`ADOPT`/`SOAP`/`Prodigy`/`Lion`/`Adafactor`/`Schedule-Free`), `WeightEMA`, `LossScaler` global gate | `config`, `dtype`, `failure`, `graph`, `shape` (promoted from `PRIVATE_DEPENDS` to `PUBLIC_DEPENDS` in phase 3), plus `device_kernels`, `allocation`, `execution`, `ops`, `seam` private | `layers/nn`, `layers/train`, `layers/io`, `core/profile` |
| `core/device_kernels` | Fused SYCL launchers (`STANDALONE` library `sushiai_device`) for global overflow reduction, EMA, Lion, ADOPT, Adafactor, Schedule-Free, Prodigy, Muon/MuSGD, TrustRatio, AGC, cautious weight decay/masking, gradient centralization | `SushiBLAS`, `SushiRuntime`, `device_kernels/export.hpp` (`<sycl/sycl.hpp>` in `.cpp` only) | Every other `SushiAI/*` module header (standalone rule) |
| `layers/train` | `ParameterGroupAssigner` (Role, Prefix, LLRD, muP, `warmup_bias_lr`, `nbs` scaling), `MicroBatchStep`, `SAMStep`, `LRFinder`, `bind_ema_slots`, `ValidationRunner`, `MetricMean`, `EarlyStopping`, `CheckpointPolicy` (abstract `CheckpointStore`), `MetricSink` (JSONL, CSV), `RunMonitor`, `SpikeGuard` | `config`, `data`, `dtype`, `failure`, `graph`, `nn`, `optim`, `seam`, `shape` (`allocation`, `autograd`, `execution`, `profile` private in `.cpp` only) | `layers/io`, domain modules, `profile/profile.hpp` or `autograd/*` in public headers |
| `layers/io` | `.sushi` EMA persistence via `Optim::RunState`, atomic writes via `committed_file.cpp`, Model Soup checkpoint merger | `config`, `dtype`, `failure`, `nn`, `optim`, `shape` (`allocation`, `seam` private) | `core/data`, `layers/train`, domain modules |
| `applications/programs` | `sushiai train` v7 wiring, `ValidationPass`, `RunLifecycle`, the `.sushi` `CheckpointStore` adapter (`RunCheckpointStore`), `SIGINT`/`SIGTERM` interrupt-time save, `sa inspect`, `sushiai lr-find`, and `sushiai average` binaries (link-time `domains_*` / `domains_*_none` selection, zero `#if` in source) | Public headers of linked libraries | Private `source/` headers, `<sycl/sycl.hpp>` |

### Compile-once and determinism invariants

- `CompiledStep::compile_count()` stays `1` on every single-plan step; `MicroBatchStep` compiles two plans (`micro_step` and `update_step`), each with `compile_count() == 1`, and allocates zero bytes in `TensorPool` after step 1.
- Every per-step hyperparameter (group learning rates, bias corrections, EMA decay, reciprocal accumulation scale, cautious flag) travels via `Optim::StepScalars` pinned host memory rewritten in `before_replay()`.
- Every new optimizer, schedule, accumulator, and EMA passes a deterministic resume gate: `train(20) -> save -> resume(30)` equals `train(50)` bit-for-bit when `"deterministic": true`.

## Phases

Inline execution, hierarchy first. Phases 1 to 6 share one `sa build` and one `sa test`; each later phase names the test that closes it.

| Id | Phase | State |
| --- | --- | --- |
| 1 | Whole-step overflow gate (B-108) and train.json version 7 config exposure (precision, loss scaling, fusion, rematerialise). Done when: one NaN gradient freezes every parameter and a version 7 file runs fp16 mixed precision with compile_count == 1 | verified |
| 2 | Open RateSchedule interface, ScheduleRegistry, and WSD, OneCycle, CosineRestarts, Linear, and InverseSqrt schedules. Done when: all schedules match analytic curves to 1e-12 and adding one needs zero edits to training_program.cpp | verified |
| 3 | ParameterGroup, Train::ParameterGroupAssigner (Role, Prefix, LLRD, muP scaling), and MicroBatchStep gradient accumulation. Done when: grad_accum_steps 4 matches batch 32 within fp32 tolerance with distinct per-group LR and decay | verified |
| 4 | WeightEMA, SWA, and Model Soup averaging behind StepRecorder with .sushi run-state persistence. Done when: EMA updates inside CompiledStep, freezes on global overflow, and round-trips bit-identically across resume | verified |
| 5 | MuSGD over the units NewtonSchulz and MuonDirection, and Lion, as optimizer registry rows with fused replay-invariant kernels (B-39). Done when: one step of each equals its double-precision host reference and its state round-trips a run checkpoint | built |
| 6 | The life of a run on one machine: ValidationRunner over EvaluationStep on the averaged weights, EarlyStopping, CheckpointPolicy (last, best, keep_top_k), MetricSink (JSONL, CSV) and SpikeGuard, read from the training file. Done when: a run validates each epoch, stops on patience, keeps its best checkpoint and writes one metric line per epoch | verified |
| 7 | GradientTransformChain: ZeroNaNs, ClipByValue, ClipByGlobalNorm, ClipByBlockRMS, AGC and GradientCentralization, one type per transform, recorded before the update. Done when: a chain of the six equals its host reference and the clip_norm key of today is the chain's ClipByGlobalNorm | building |
| 8 | CompositeOptimizer and the pure Muon row with Polar Express coefficients. Done when: Muon on the matrices with AdamW on the rest equals the two run apart, under one compile | building |
| 9 | ADOPT, Cautious Weight Decay and cautious update masking on the AdamW kernel. Done when: each equals its reference spelling over five steps and resumes bit-identically | building |
| 10 | Adafactor, Prodigy and Schedule-Free AdamW and SGD as registry rows. Done when: each equals its reference over five steps and resumes bit-identically | planned |
| 11 | SOAP and the trust-ratio rows LARS and LAMB. Done when: each equals its reference over five steps, SOAP across one refresh of its preconditioner | planned |
| 12 | SAM and ASAM as SAMStep, a two-pass step over one pair of compiled plans. Done when: the update from the perturbed gradient equals its host reference and each plan compiles once | planned |
| 13 | LRFinder and sushiai inspect, a host dry run of a training file. Done when: inspect prints parameter counts, arena bytes and fusion declines with no device, and the finder's curve equals a sweep run by hand | building |
| 14 | Interrupt-time save: SIGINT and SIGTERM end the run after the current update with a run checkpoint. Done when: an interrupted run, resumed, reaches the loss of an uninterrupted one | building |

### Work

<!-- work:begin -->
- [2026_12_20_TRAINING_ENGINE](../../agent/2026_12_20_TRAINING_ENGINE/REPORT.md): 1, 2, 3, 4, 5, 6
<!-- work:end -->

## Open questions

None.
