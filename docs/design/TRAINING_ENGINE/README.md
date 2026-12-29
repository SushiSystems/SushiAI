# Training engine

**Status:** Open — phases 19 to be verified

**About:** How SushiAI trains a model: its optimizers, rate schedules, parameter groups, gradient accumulation, weight averaging, update gate and the life of a training run.
**Modules:** modules/core/optim, modules/layers/train, applications/programs

## Problem

A training run has to be efficient, repeatable and able to say how well it is doing. SushiAI
compiles a step once and replays it with no steady-state allocation; the choices around that step
are what decide model quality: optimizer, rate schedule, parameter groups, accumulation, weight
averaging, stability, validation and checkpoints.

Every run needs the same loop. Were the anchor and anchor-free detection runs to drive loops of
their own, a detector, which is what most vision training here produces, would be trained without
seeing its validation score.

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
| Scope | Training only. What belongs to a model (a layer, an initialiser, an objective) is [ADAPTATION](../ADAPTATION/README.md)'s |
| MuSGD | One optimizer, as its reference is one: `Optim::MuSGD` moves a parameter of rank 2 or more, with at least two rows and two columns, along the orthogonalised momentum and then applies SGD to every parameter. It is built from two units a later `"muon"` row reuses, `Optim::NewtonSchulz` and `Optim::MuonDirection` |

| Muon scale | `sqrt(max(1, rows / columns))`, read from the last two extents of the layer's weight as the reference reads them. In the channel-last layout that is 1 for a square convolution window and `out_features / in_features` for a `Linear` |
| Parity oracle | No second, unfused update path. Each optimizer's test compares the fused kernel with a double-precision host reference written apart from it |
| Scalar layouts | The tuple an update kernel reads is declared once, in `optim_kernels.hpp` (`AdamWScalar`, `SGDScalar`, `MuonScalar`, `LionScalar`); the optimizer and its kernel both name it |
| 8-bit AdamW | Withdrawn. Lion keeps one buffer, which reaches the memory target without block-wise quantisation kernels |
| Mid-epoch loader cursor | Withdrawn. A run checkpoint already records the epoch and the batch, `EpochPlan::first_batch` restarts there, and an epoch's order is a function of the seed and the epoch |
| Background checkpoint writer | Withdrawn until a measured write time shows a step waiting on the disk. `committed_file.cpp` already writes a checkpoint to a temporary name and renames it |
| Loss-changing roles | `ObjectiveLeaves` accepts `soft_labels` and `sample_weight` by name, and `match_roles` refuses data publishing a role the step would ignore (2026-12-22, [augmentation](../DATASETS/AUGMENTATION.md)) |

## Literature review

- **Muon, Moonlight and Polar Express** (Jordan et al., 2024; Liu et al., 2025; Amsel et al.,
  2025): momentum orthogonalised by Polar Express polynomials, scaled by the Moonlight update-RMS
  factor $0.2\sqrt{\max(m, n)}$, with weight decay.
- **ADOPT** (Taniguchi et al., 2024): takes the current gradient out of Adam's second-moment
  denominator, which guarantees convergence for any $\beta_2$ at no extra memory.
- **Lion** (Chen et al., 2023): sign updates over one buffer, for 6 to 12 GB devices.
- **Schedule-Free** (Defazio et al., 2024): iterate interpolation that needs no stopping horizon.
- **LAMB** (You et al., 2020): a layer-wise trust ratio that keeps large-batch training stable; the
  published ResNet recipes use it.
- **SAM and ASAM** (Foret et al., 2021; Kwon et al., 2021): a sharpness-aware perturbation that
  improves generalisation, at the price of a second gradient pass.
- **Cautious weight decay, cautious update masking, adaptive gradient clipping and gradient
  centralisation** (arXiv:2510.12402, 2025; Liang et al., 2024; Brock et al., 2021; Yong et al.,
  2020): decay only where parameter and update signs agree, discard discordant updates, bound
  gradient norms per unit and centre them.
- **Schedules:** warmup-stable-decay (Hu et al., 2024), OneCycle (Smith and Topin, 2019) and SGDR
  (Loshchilov and Hutter, 2017). `ReduceLROnPlateau` is set aside: a rate that moves on a noisy
  batch metric breaks fixed-iteration determinism.
- **Averaging and spike detection:** SWA and Model Soup (Izmailov et al., 2018; Wortsman et al.,
  2022), loss-spike rollback (Chowdhery et al., 2022).
- **Gradient transforms as a chain** (Optax): keeps clipping and hygiene out of each optimizer.
- **Detection recipes** (Ultralytics): a per-group warmup start for biases, momentum warmup and
  weight decay scaled by a nominal batch size.

## Design

Two pages hold the interface specifications, kernel contracts, the JSON schema and the layering
checks:

- [OPTIMIZERS_AND_SCHEDULES.md](OPTIMIZERS_AND_SCHEDULES.md): the `RateSchedule` interface and
  registry, parameter groups and `Train::ParameterGroupAssigner`, `CompositeOptimizer`, Muon,
  MuSGD, ADOPT, Lion, Schedule-Free, LAMB, SAM and ASAM, cautious weight decay and masking,
  gradient centralisation and adaptive clipping.
- [LIFECYCLE_AND_STABILITY.md](LIFECYCLE_AND_STABILITY.md): the whole-step overflow gate,
  `MicroBatchStep`, `WeightEMA`, the training file's version 7, the loss-spike guard, validation,
  early stopping, the checkpoint policy, metric sinks, `sushiai inspect`, `sushiai lr-find`, and
  one loop for every run.

[STEP_TRAFFIC.md](STEP_TRAFFIC.md) proposes how a step waits for the device once instead of seven
times, phase 19.

### Module and include boundaries

Every new unit keeps SushiAI's acyclic tier DAG (`core` < `layers` < domains) intact:

| Module | Owns in this design | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `core/config` | `K_TRAIN_VERSION = 7`, primitive keys (`grad_accum_steps`), opaque `Config::Value` holders | `dtype`, `failure`, `shape`, `seam` | `optim`, `nn`, `train`, `io`, `nlohmann` in headers |
| `core/optim` | `RateSchedule`, schedules, `ParameterGroup`, `GradientTransformChain`, `CompositeOptimizer`, the optimizers (`Muon`, `MuSGD`, `ADOPT`, `Lion`, `Schedule-Free`, `LAMB`), `WeightEMA`, the `LossScaler` gate | `config`, `dtype`, `failure`, `graph`, `shape`, plus `device_kernels`, `allocation`, `execution`, `ops`, `seam` private | `layers/nn`, `layers/train`, `layers/io`, `core/profile` |

| `core/device_kernels` | Fused SYCL launchers (`STANDALONE` library `sushiai_device`): overflow reduction, EMA, Lion, ADOPT, Schedule-Free, Muon and MuSGD, the trust ratio, adaptive clipping, cautious decay and masking, centralisation | `SushiBLAS`, `SushiRuntime`, `device_kernels/export.hpp` (`<sycl/sycl.hpp>` in `.cpp` only) | Every other `SushiAI/*` module header |

| `layers/train` | `ParameterGroupAssigner` (Role, Prefix, LLRD, muP, `warmup_bias_lr`, `nbs` scaling), `MicroBatchStep`, `SAMStep`, `LRFinder`, `bind_ema_slots`, `ValidationRunner`, `MetricMean`, `EarlyStopping`, `CheckpointPolicy` (abstract `CheckpointStore`), `MetricSink` (JSONL, CSV), `RunMonitor`, `SpikeGuard` | `config`, `data`, `dtype`, `failure`, `graph`, `nn`, `optim`, `seam`, `shape` (`allocation`, `autograd`, `execution`, `profile` private in `.cpp` only) | `layers/io`, domain modules, `profile/profile.hpp` or `autograd/*` in public headers |
| `layers/io` | `.sushi` EMA persistence via `Optim::RunState`, atomic writes via `committed_file.cpp`, Model Soup checkpoint merger | `config`, `dtype`, `failure`, `nn`, `optim`, `shape` (`allocation`, `seam` private) | `core/data`, `layers/train`, domain modules |
| `applications/programs` | `sushiai train` v7 wiring, `ValidationPass`, `RunLifecycle`, the `.sushi` `CheckpointStore` adapter (`RunCheckpointStore`), `SIGINT`/`SIGTERM` interrupt-time save, `sa inspect`, `sushiai lr-find`, and `sushiai average` binaries (link-time `domains_*` / `domains_*_none` selection, zero `#if` in source) | Public headers of linked libraries | Private `source/` headers, `<sycl/sycl.hpp>` |

### Compile-once and determinism invariants

- `CompiledStep::compile_count()` stays `1` on every single-plan step; `MicroBatchStep` compiles two plans (`micro_step` and `update_step`), each with `compile_count() == 1`, and allocates zero bytes in `TensorPool` after step 1.
- Every per-step hyperparameter (group learning rates, bias corrections, EMA decay, reciprocal accumulation scale, cautious flag) travels via `Optim::StepScalars` pinned host memory rewritten in `before_replay()`. Each is held as the double it was computed in and rounded once to float32, and an update kernel reads the copy of its element type: a float64 slot steps in double, and a float32 kernel reads no double, so it runs on a device without float64.
- Every new optimizer, schedule, accumulator, and EMA passes a deterministic resume gate: `train(20) -> save -> resume(30)` equals `train(50)` bit-for-bit when `"deterministic": true`.

## Phases

Hierarchy first. Phases 1 to 6 share one `sa build` and one `sa test`; each later phase names the
test that closes it.

| Id | Phase | State |
| --- | --- | --- |
| 1 | Whole-step overflow gate (B-108) and the version 7 training-file exposure of precision, loss scaling, fusion and rematerialisation. Done when: one NaN gradient freezes every parameter and a version 7 file runs fp16 mixed precision with compile_count == 1 | verified |
| 2 | The open `RateSchedule` interface and registry, with warmup-stable-decay, OneCycle, cosine restarts, linear and inverse square root schedules. Done when: all schedules match their analytic curves to 1e-12 and adding one needs no edit to `training_program.cpp` | verified |
| 3 | `ParameterGroup`, `Train::ParameterGroupAssigner` (role, prefix, layer-wise decay, muP) and `MicroBatchStep` accumulation. Done when: `grad_accum_steps` 4 matches batch 32 within fp32 tolerance with distinct per-group rate and decay | verified |
| 4 | `WeightEMA`, SWA and model averaging behind `StepRecorder`, with `.sushi` run-state persistence. Done when: the average updates inside the compiled step, freezes on a global overflow and round-trips bit-identically across a resume | verified |
| 5 | MuSGD over `NewtonSchulz` and `MuonDirection`, and Lion, as registry rows with fused replay-invariant kernels (B-39). Done when: one step of each equals its double-precision host reference and its state round-trips a run checkpoint | verified |
| 6 | The life of a run on one machine: validation on the averaged weights, early stopping, checkpoint policy (last, best, keep top k), metric sinks (JSONL, CSV) and the loss-spike guard, read from the training file. Done when: a run validates each epoch, stops on patience, keeps its best checkpoint and writes one metric line per epoch | verified |
| 7 | `GradientTransformChain`: zero NaNs, clip by value, by global norm and by block RMS, adaptive clipping and centralisation, one type per transform, recorded before the update. Done when: a chain of the six equals its host reference and the `clip_norm` key of today is the chain's global-norm clip | verified |
| 8 | `CompositeOptimizer` and the pure Muon row with Polar Express coefficients. Done when: Muon on the matrices with AdamW on the rest equals the two run apart, under one compile | verified |
| 9 | ADOPT, cautious weight decay and cautious update masking on the AdamW kernel. Done when: each equals its reference spelling over five steps and resumes bit-identically | verified |
| 10 | Schedule-Free AdamW and SGD as registry rows. Done when: each equals its reference over five steps and resumes bit-identically | verified |
| 11 | LAMB as a registry row. Done when: it equals its reference over five steps and resumes bit-identically | verified |
| 12 | SAM and ASAM as `SAMStep`, a two-pass step over one pair of compiled plans. Done when: the update from the perturbed gradient equals its host reference and each plan compiles once | verified |
| 13 | `LRFinder` and `sushiai inspect`, a host dry run of a training file. Done when: inspect prints parameter counts, arena bytes and fusion declines with no device, and the finder's curve equals a sweep run by hand | verified |
| 14 | Interrupt-time save: SIGINT and SIGTERM end the run after the current update with a run checkpoint. Done when: an interrupted run, resumed, reaches the loss of an uninterrupted one | verified |
| 15 | One epoch loop for every run: the anchor and anchor-free runs drive `run_epochs` through `EpochSteps`. Done when: a detection run accepts `checkpoint_policy`, `metric_sinks`, `spike_guard`, `save_on_signal` and a thaw, and no program refuses one of them by objective type | verified |
| 16 | Detection validation: a validation pass behind an interface, with a detection form that decodes the averaged weights and reports mAP@0.5 and mAP@0.5:0.95. Waits on: 15. Done when: a detection run writes both per epoch, stops on patience over them and keeps the checkpoint of the best | verified |
| 17 | Accumulation for the detection runs: `MicroBatchStep` carries the host stage of a detection step (B-227). Waits on: 15. Done when: at `grad_accum_steps` 4, four equal micro batches move the weights of an anchor run as one of them does, and those of an anchor-free run, whose loss is a sum, four times as far, within fp32 tolerance | verified |
| 18 | Warmup and batch scaling as the reference recipes use them: a per-group warmup start, momentum warmup and weight decay scaled by a nominal batch size (B-225). Done when: rate, momentum and decay per update equal a host table over the warmup and after it | verified |
| 19 | The host's traffic of a step in one wait: inputs, objective leaves and step scalars reach the device in the step's first task, the loss and the measured outputs come back in its last (STEP_TRAFFIC.md). Waits on: LAYERED_EXECUTION phase 12, and the owner's word on StepScalarView. Done when: a step of a class loss waits for the device once with compile_count 1, and every optimizer trains the same bytes as before | planned |

### Work

<!-- work:begin -->
- [2026_12_20_TRAINING_ENGINE](../../agent/2026_12_20_TRAINING_ENGINE/REPORT.md): 1, 2, 3, 4, 5, 6
<!-- work:end -->

## Open questions

None.
