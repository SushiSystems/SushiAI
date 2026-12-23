# Training lifecycle, accumulation, stability, and inspection

Detail page for [TRAINING_ENGINE](README.md) phases 1, 3, 4, 6 and 13 to 17. Covers whole-step overflow gating, single-machine gradient accumulation, weight EMA and SWA, `train.json` version 7, stability guards, lifecycle observers, validation, atomic checkpointing, and `sa inspect`.

## 1. Whole-step overflow gate (closes B-108)

One overflowed gradient freezes the whole step, and the step is still compiled once:

1. `Optim::LossScaler` holds one `Int64` arena of `parameter_count + 1` elements. The last is the total of the step, the `[1]` view `LossScaler::overflow()` returns.
2. `record_screens()` records one `count_nonfinite` reduction per gradient into the first `parameter_count` elements, then one task, `DeviceKernels::record_global_overflow_reduce`, that reads those counts and writes their sum into the total.
3. Every fused optimizer kernel declares a read of the total, so SushiRuntime orders every update after every screen. A kernel that reads a non-zero total returns before it touches a parameter, a moment or a momentum buffer. A `WeightEMA` kernel (phase 4) declares the same read.
4. `LossScaler::after_replay()` reads back the one 8-byte total and advances `LossScaleState`.

Decisions made while building phase 1:

| Subject | Decision | Reason |
| --- | --- | --- |
| Kernel signature | `record_adamw_fused_slot`, `record_sgd_fused_plain` and `record_sgd_fused_momentum` take `const SushiBLAS::Tensor* overflow`, null for an optimizer without a scaler, where they took a host pointer and a slot index | Only a declared device read lets the runtime order the update after the screens |
| Optimizer surface | `Optimizer::step_overflow()` and `LossScaler::overflow()` return the total; the per-slot `gradient_gate()` and `gate()` are gone | A step has one verdict, so the surface has one element |
| Read variants | `Detail::record_update` in `core/device_kernels/source/update_reads.hpp` records one update functor under four read sets: none, the clip factor, the total, both | An optimizer without a scaler declares no read; one functor keeps the four spellings identical |
| Identity of the totalling task | `Ops::K_OVERFLOW_TOTAL`, `sushiai.optim.overflow_total`, listed in `Graph::K_UNLOWERED` | The task is recorded beside the graph, as the clip's tasks are, and a profile names it |
| Mechanism named by B-108 | The entry asks for a task that "writes a gradient"; the update reads the total and writes nothing extra | A write to every gradient costs one pass over the model per step. The promise of the entry, one overflowed gradient freezes every parameter, is the one tested |

## 2. Single-machine gradient accumulation (`MicroBatchStep`)

`modules/layers/train/include/SushiAI/train/micro_batch_step.hpp` lifts the micro-batch accumulation pattern already proven in `Distribution::ReplicaStep` onto single-machine training while keeping `compile_count == 1` and zero kernel branching.

### Two-plan structure

A trainer owns one `Train::BatchStep`. With `TrainerOptions::accumulation_steps` of 1 it is a `TrainingStep`, unchanged. Above 1 it is a `MicroBatchStep`, which compiles two plans over the one graph and the one pool:

1. **The plan of a batch** (`step()`, `compile_count == 1`): that of a `TrainingStep` made with `OptimizerPlacement::Deferred`, which records and steps no update. It lowers the forward and backward graph and records, behind it, the write of the loss scale, one `sum += gradient` task per parameter from `Optim::GradientAccumulator::summing()`, and the buffer updates.
2. **The plan of the update** (`update_step()`, `compile_count == 1`): a `Graph::CompiledStep` over no node whose trailing work is the release of `GradientAccumulator::releasing()`, `before_update`, the optimizer with its screens, its total and its clip, and `after_update`. The release writes `sum * (1 / pending)` over each gradient tensor and zeroes the sum in the same task.

Every optimizer, loss scaler and clip reads the gradient tensors of its slots in the update plan as it does in a `TrainingStep`, so none of them knows that accumulation occurred (LSP). `MicroBatchStep::run()` runs one batch and `update()` applies one update; the owner of the step decides when.

Decisions made while building phase 3:

| Subject | Decision | Reason |
| --- | --- | --- |
| Where the sums live | `Optim::GradientAccumulator` in `core/optim`. The sum is a `BLASOps::axpy` with a factor of 1; the release is `record_release_mean` of `core/device_kernels` | `layers/train` may not include `device_kernels`. The factor of a sum never changes, so the library's `axpy` serves it; the release reads `1 / pending` at replay, which `scal` bakes in at record time |
| What the optimizer reads | The release writes the mean over the gradient tensor of each slot | The optimizer, the clip and the scaler hold those tensors already; slots over `accum_grads[i]` would need a second optimizer or a rebind |
| Scale and zero | One task per parameter does both | The design listed them as steps 1 and 6 of the update; two tasks would read and write each sum twice |
| The factor | `1 / pending`, the batches summed since the last update, from a one-element `StepScalars` | The batches an epoch leaves over update as their own mean, and no sum crosses an epoch or a checkpoint |
| Who counts to K | `Train::UpdateCycle`, which `Trainer::fit` and `run_epoch_loop` of `applications/programs` both hold; `MicroBatchStep` holds no K | A checkpoint, a schedule and an epoch boundary are the loop's business, and each needs to know where an update falls. One counter keeps the two loops on one rule for the batches an epoch leaves over |
| One step type for the trainer | `Train::BatchStep`, which `TrainingStep` and `MicroBatchStep` implement; `MicroBatchStepOptions` holds no placement | The trainer held two owners and a flag. A `TrainingStep` answers `update()` with a refusal and `pending()` with 0, so a caller that asks first never meets it |
| Composition | `MicroBatchStep` owns a `TrainingStep` made with a third placement, `Deferred` | The host stage, the fusion selector and the buffer updates of a batch come from the one unit that already compiles them |
| Loss scale | A recorder of the batch plan copies the scaler's scale into its factor before every batch | The optimizer's own write happens before the update replay, after the batches that needed it; a scale that grew or backed off would be unscaled by the wrong factor |
| Buffer updates | Running statistics blend once per batch, in the batch plan | It matches a step that updates in every run. `AccumulatedBatchNormRecorder` is not built; backlog B-226 holds it |
| Run counts | `restore_run_count` restores the batch plan alone | Its replays draw the random numbers of the graph; the update plan draws none |
| Identities | `Ops::K_STEP_RELEASE`, declared with `Ops::step_op` | `step_op` marks an identity as a task a step records beside the graph, so a new optimizer or recorder edits `ops.hpp` alone. `Graph::K_UNLOWERED` keeps the three sub-tasks of a node's row |
| Runs that accumulate | The trainer run of `sushiai train`. The `anchor`, anchor-free and cluster runs refuse `grad_accum_steps` above 1 through `check_update_per_batch`; backlog B-227 holds them | Each of the three drives a step of its own, and a silent single-batch update under a file that asks for four would train another model |

## 3. Weight EMA, SWA, and Model Soup (closes B-39)

### Layering-safe `Optim::WeightEMA` (`core/optim`)

`core/optim` must not include `layers/nn/model_state.hpp`. Therefore `Optim::WeightEMA` takes the tensors it follows as slots of a name and a live tensor, and owns one shadow per slot:

```cpp
struct EMASlot
{
    std::string name;
    SushiBLAS::Tensor source;
};

struct EMAOptions
{
    double decay = 0.9999;
    double warmup_tau = 2000.0;
    std::uint64_t update_every = 1;
    bool swa_mode = false;
    std::uint64_t swa_start_step = 0;
};
```
Source: `modules/core/optim/include/SushiAI/optim/weight_ema.hpp`

- `WeightEMA final : public Graph::StepRecorder, public Optim::RunStateKeeper` plugs into `TrainingStepOptions::after_update` and `TrainerOptions::after_update`.
- `before_replay()` writes the share of the live value, `ema_weight_at(options, followed)`, into a 1-float `StepScalars` buffer: `1 - d(n)` with `d(n) = decay * (1 - exp(-n / warmup_tau))` for the n-th averaged update, `1 / n` in `swa_mode`, and 0 for an update the average leaves out.
- `record_into_step()` records one `DeviceKernels::record_ema_slot` task per slot, which reads the overflow count of the `LossScaler` the average was made with and leaves the shadow on a non-zero count.
- `append_run_state()` lists every `"ema." + slot.name` tensor and the `"ema.updates"` count, and `IO::save_run_checkpoint()` and `IO::load_run_checkpoint()` take a list of `RunStateKeeper`s, so the average is saved and restored through the SACP version 2 run-state section.
- In `layers/train`, `Train::bind_ema_slots(NN::ModelState&)` lists every float32 and float64 parameter and buffer, BatchNorm running statistics included.
- `WeightEMA::exchange(backend)` swaps every shadow with its tensor and a second call swaps them back; `sushiai train` writes the file `ema.checkpoint` names between the two.

Decisions made while building phase 4:

| Subject | Decision | Reason |
| --- | --- | --- |
| The kernel's arithmetic | `shadow + s * (live - shadow)` below a share of one half and `live - (live - shadow) * (1 - s)` from it on, and no write at a share of 0 | Both ends are exact: a share of 1 is the first value of a uniform mean and must replace the shadow, and an update that is left out must not read a tensor that went non-finite |
| What is counted | `followed`, the updates a step applied; a step the scaler skipped is left out in `after_replay` | The cadence, the warm-up and the count of a uniform mean all derive from the one number, so one scalar resumes the average bit for bit |
| Persistence | A new interface, `Optim::RunStateKeeper`, and a list of keepers on the two run-checkpoint functions. `Optim::Optimizer` implements it too, so `layers/io` walks one list, the optimizer first | The optimizer does not own the average, and the strict reader must know every record of the section; a keeper appends to the one listing the reader already checks |
| What skips an update | `Optim::UpdateGate`, which `LossScaler` implements and the average reads | The average needs the overflow count and the skip flag, and nothing else of a scaler; a spike guard of the lifecycle phases is a second gate |
| A file with and without `ema` | A checkpoint written with the average is refused by a run without it, and the reverse | The run-state section is read strictly both ways; `weights` starts a run from such a file |
| Where the shadows start | `make()` copies the tensors, and `restart()` copies them again; `prepare_run` calls it for a run that does not resume | The average must be a keeper before a resume loads the state, which is before a fresh run has initialised its weights |
| Using the average | `Optim::EvaluationWeights`: `enter_evaluation()` and `leave_evaluation()`, and `with_evaluation_weights` around a piece of work, in place of a shadow `ModelState` | A model state owns its tensors; an exchange needs no third copy of the model. The two calls cannot be confused the way two calls of one toggle can, and the validation runner takes the interface without naming the average |
| `averaged_weights` | A top-level key of the training file: the file of the averaged weights, refused by the run without `ema` or a schedule-free optimizer | Without it the average could be read from the run state alone, which `sushiai inference` does not read. `core/config` resolves every path of the file, so the key sits beside `checkpoint` and `core/optim` reads no path |
| `eval_with_ema` | Not read; the key is refused as unknown | `ValidationRunner` of phase 6 is its only reader |
| Runs | The trainer, `anchor` and anchor-free runs record the average; a file with `ema` and a `cluster` section is refused (backlog B-229) | The cluster step's `after_update` is the parameter publish, and its checkpoint is written by the master |
| Model Soup | `IO::average_checkpoints` and the program `sushiai average`: a host-side uniform mean over the records of `.sushi` files, with no model and no engine | A soup is taken over files a run already wrote, so it needs only the record reader and writer. Float records are summed in float64; an integer record is taken from the first file, since a mean of counts is no count; half is refused until a checkpoint writes it |
| Greedy soup | Not built | It needs a validation metric per candidate, which the validation phase supplies |

## 4. `train.json` version 7 schema (`core/config`)

`K_TRAIN_VERSION` increments from 6 to 7 in `modules/core/config/include/SushiAI/config/train_config.hpp`. Versions 1 through 6 continue parsing with their existing version gates; version-7 keys in older files return `InvalidDescription`.

To keep `core/config` free of upward dependencies, `TrainSpec` holds an opaque `Config::Value` for each section a higher module reads, `precision`, `fusion` and `rematerialise` among them, and a scalar only for a control no module owns the vocabulary of (`grad_accum_steps`):

| Version-7 key | Type | Parsed by | Meaning |
| --- | --- | --- | --- |
| `precision` | string or object | `core/graph` (`read_precision_section`) | `"fp32"` (default) and `"fp16"`, plus optional `loss_scaling` options; `"bf16"` joins them with [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 6 |
| `fusion` | bool or object | `core/graph` (`read_fusion_section`) | `true` (default), `false`, or `{ "enabled": true, "disabled": ["gemm+bias+gelu"] }` |
| `rematerialise` | string | `core/graph` | `"im2col"` (default), `"off"`, or `"checkpoint"` (segment checkpointing) |
| `grad_accum_steps` | int >= 1 | `core/config` (`TrainSpec::grad_accum_steps`) | The batches one update reads; default 1. `Train::TrainerOptions::accumulation_steps` takes it |
| `ema` | object | `core/optim` (`read_ema_section`) | `decay`, `warmup_tau`, `update_every`, `swa_mode`, `swa_start_step` |
| `averaged_weights` | path | `core/config` (`TrainSpec::averaged_weights`) | The file the averaged weights are written to; the run refuses it without `ema` or a schedule-free optimizer |
| `parameter_groups` | array / object | `layers/train` (`read_parameter_groups`) | An array of pattern rules, or an object of the type `role`, `llrd` or `mup`; absent sorts by role |
| `freeze` | array of strings or `{match, until_epoch, unfreeze_warmup_steps}` objects | `layers/nn` + `layers/train` | Permanent freeze rules or gradual unfreezing schedule |
| `adapters` | object | `layers/nn` | Declarative PEFT (`lora`, `dora`, `qlora`); see [ADAPTATION](../ADAPTATION/PEFT_DISTILLATION_AND_QAT.md) |
| `validation` | object | `core/config` (`TrainSpec::validation`) | A `data` block, `every_epochs` (default 1) and `use_ema`, which is refused without `ema` |
| `early_stopping` | object | `layers/train` (`read_early_stopping_section`) | `metric`, `split`, `mode` (`min`/`max`), `patience`, `min_delta` |
| `checkpoint_policy` | object | `layers/train` (`read_checkpoint_policy_section`) | `directory`, `metric`, `split`, `mode`, `save_last`, `save_best`, `keep_top_k` |
| `spike_guard` | object | `layers/train` (`read_spike_guard_section`) | `sigma_threshold`, `decay`, `warmup_steps`, `max_consecutive` |
| `metric_sinks` | array | `layers/train` (`read_metric_sinks_section`) | Entries of `{type, path}`; the types are `jsonl` and `csv` |
| `save_on_signal` | bool | `core/config` (`TrainSpec::save_on_signal`) | True ends the run behind its current update on SIGINT or SIGTERM and writes `checkpoint` where it stood; refused without `checkpoint` |

Decisions made while building phase 1, which reads the first three rows:

| Subject | Decision | Reason |
| --- | --- | --- |
| Version gate | `K_TRAIN_GRAPH_KEYS_VERSION`, 7, admits `precision`, `fusion` and `rematerialise`. Every other row of the table stays an unknown key until the phase that reads it | A file must not state a key no code reads |
| Refused names | `"bf16"`, `"fp8"`, `stochastic_rounding` and `"checkpoint"` are refused as names this build does not know | [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 6 adds `bf16`; the other names have no phase |
| Reader of `loss_scaling` | `Graph::PrecisionSection::loss_scaling` carries the member as stated and `Optim::read_loss_scaling` reads it | `LossScaleOptions` belongs to `core/optim`, which `core/graph` does not depend on |
| Default of `loss_scaling` | On with the default options for a run that narrows, off for one that does not; `true`, `false` or an object of options overrides it | Half underflows a small gradient without a scale; fp32 has no such floor to guard |
| Cluster | A file that scales its loss and has a `cluster` section is `Unsupported` | The replicas hold no scaler; [LAYERED_EXECUTION](../LAYERED_EXECUTION/README.md) owns that path |
| Where the keys are applied | `Apps::GraphControls`, owned by `TrainingSetup`, writes them into `Train::GraphOptions`, and `prepare_run` attaches the `LossScaler` before `start_state` | The probe trace and the training trace read one set of options, and a resumed run finds a scaler to restore its scale into |
| Dependency | `core/graph` names `config` as a public dependency | Its three section headers take a `Config::Value` |

## 5. The loss-spike guard (phase 6)

`Train::SpikeGuard` keeps an exponentially weighted mean $\mu_L$ and variance of the losses it called healthy. A loss is a spike when it is not finite, or, once `warmup_steps` healthy losses have been seen, when $L_t > \mu_L + k \sigma_L$ with $k$ = `sigma_threshold` (default 8). A spike does not enter the moments, so one outlier cannot widen the band that judges the next. The program logs each spike as a `WARN` with the epoch, the batch, the loss, the mean and the deviation, and ends the run with `InvalidDescription` after `max_consecutive` spikes in a row (default 5), naming the learning rate and `clip_norm` as remedies.

| Subject | Decision | Reason |
| --- | --- | --- |
| `action: skip` | Withdrawn | The host reads the loss after the compiled step has applied its update; there is nothing left to skip. Skipping the update of a non-finite gradient is the overflow gate of section 1, inside the step |
| `action: rollback_and_scale_lr` | Withdrawn | It needs a second copy of every weight and optimizer tensor, taken on a cadence, and a rewrite of the schedule's base rate mid-run. A diverging run is restarted from `best.sushi` with a lower rate instead, which the checkpoint policy makes possible |
| Run state | The guard keeps none; a resumed run warms up again | Its moments describe the recent loss, which a resumed run re-reads within `warmup_steps` steps |
| Gradient-norm telemetry | Not built in phase 6 | The norm is known inside the step only; phase 7's `ClipByGlobalNorm` publishes it, and a sink column follows that |

## 6. Validation, early stopping, checkpoint policy and metric sinks (phase 6)

The units live in `modules/layers/train` and touch neither a file nor an engine by themselves; `applications/programs` supplies the streams, the checkpoint writer and the epoch loop. `modules/layers/train/README.md`, section "What a run does at the end of an epoch", describes each unit as built.

| Unit | Module | Role |
| --- | --- | --- |
| `ValidationRunner` | `layers/train` | Runs every batch of a dataset through one `EvaluationStep`, compiled once, and returns the mean of each metric the objective measures |
| `MetricMean` | `layers/train` | The mean of the loss and of each metric over the steps of an epoch, in place of the last batch's snapshot |
| `EarlyStopping` | `layers/train` | Counts observations without a new best beyond `min_delta`; a `RunStateKeeper` |
| `CheckpointPolicy` | `layers/train` | Decides `last.sushi`, `best.sushi` and the best `keep_top_k` epoch files, and writes through the abstract `CheckpointStore`; a `RunStateKeeper` |
| `MetricSink`, `JSONLMetricSink`, `CSVMetricSink` | `layers/train` | One record per split per epoch, to a stream the sink is given; `K_METRIC_SINK_REGISTRY` names the types |
| `RunMonitor` | `layers/train` | Writes the records of an epoch, then feeds the early stopping and the checkpoint policy |
| `ValidationPass`, `RunCheckpointStore`, `RunLifecycle` | `applications/programs` | The validation dataset and its step; `IO::save_run_checkpoint` behind `CheckpointStore`; the sink files and the calls from the epoch loop |

| Subject | Decision | Reason |
| --- | --- | --- |
| `TrainingObserver` | Withdrawn. No interface with a hook per event exists; `RunMonitor` calls three narrow types | An observer with six hooks gives every implementer six reasons to change, and the early stopping, the policy and a sink each need one of them |
| Validation loss | Not measured; the validation reports the objective's metrics | `build_evaluation_graph` hands the objective an empty `LossTrace`. A loss-bearing evaluation graph is its own piece of work, on the backlog |
| Default split | `validation` in a file that has one, else `train`; the loss of the validation split is refused before the run starts | A file that validates almost always watches the held-out value, and the refusal names the metrics it can watch |
| An epoch without a validation | Gives a validation watcher no observation; the policy still writes `last.sushi` | `patience` counts validations. A run that validates every fifth epoch must not stop after `patience` epochs |
| Order at an epoch's end | Records, early stopping, checkpoint policy | A checkpoint then holds the counter's state after that epoch, and a resumed run counts on |
| `every_steps`, `async_save`, `tta` | Not built | A step interval needs the validation inside an epoch, which no run asked for; a background writer waits on a measured write time (README, rulings of 2026-12-20); test-time augmentation belongs to the task's report |
| Console and profiler sinks | Not built as sinks | The run already prints its epoch line and its validation line, and a profiling record already times `train.validation` |
| Metric files of a resumed run | Appended to when they hold records, truncated otherwise | `epoch` and `updates` count over the whole training, so the lines of both runs form one series |
| Scope | Every run on one machine; the detection rows since phase 15. A cluster run refuses the five keys as `Unsupported` | The replica exchange drives its own epochs; wiring it is on the backlog |
| Atomic writes | `IO::save_run_checkpoint` writes through `modules/layers/io/source/committed_file.cpp` (a temporary name, a flush, a rename) | A crash never leaves a torn checkpoint |

### The interrupt-time save (phase 14)

`IO::RunProgress` (`modules/layers/io/include/SushiAI/io/run_progress.hpp`) stores `seed`, `step_runs`, `epoch` and `batch`, and `EpochPlan::first_batch` restarts a resumed run at that batch; an epoch's order is a function of the seed and the epoch, so no cursor is kept. Phase 14 adds the way into the middle of an epoch: `run_epoch_loop` asks an `Apps::StopRequest` once behind each update and returns a `LoopEnd` with the batch a resumed run reads next.

| Subject | Decision | Reason |
| --- | --- | --- |
| The key | `save_on_signal`, a boolean at the top level of the file, read by `core/config` | The program installs a signal handler for the process; the checkpoint policy of `layers/train` decides files at an epoch's end and has no use for the key |
| The file | The run's `checkpoint`, written by the driver's ordinary save with the progress the loop returned | One writer and one format; the key is refused without `checkpoint` |
| Where a run ends | Behind an update, never inside the batches of one. A request in the update that closes an epoch ends the run behind that epoch's end | An accumulated gradient is never dropped, and an epoch's validation, records and policy files are never skipped |
| The seam | `StopRequest::is_requested()`; `SignalStopRequest` answers it from a lock-free flag its handler sets | The loop and its tests need no signal, and a handler may write nothing but such a flag |
| A second signal | Ends the process: the handler gives the signal its default action back | A run stuck in a long step can still be killed |
| Exit code | 130 from `sushiai train`, with the line `interrupted: a resumed run goes on at batch B of epoch E` | A script must see that the training did not finish |
| Scope | Every run on one machine; the detection rows since phase 15. A cluster run writes its checkpoint at the end only and refuses the key as `Unsupported` | Its loop asks no request; on the backlog |

## 7. Host-side dry-run inspector (`sushiai inspect`) and LR range test (`sushiai lr-find`), phase 13

`sushiai inspect` (forwarded by `sa inspect`) has two verbs. `inspect model <model.json>` builds the model, traces it over one sample and lists every parameter and buffer with the totals of each kind; it creates no engine. `inspect training <train.json> [--budget-mib <count>]` prepares the run through `prepare_run` on a `HostExecutionBackend`, runs no step, and prints the model's state, the outputs, what the fusion pass fused and declined with each `FusionDecline` reason, and the bytes of the parameters, the buffers, the gradients, the optimizer state, the other run state keepers and each arena of the step's `MemoryPlan`. With a budget it says by how much the run is under or over and, when over, lists the remedies that apply: a smaller batch with `grad_accum_steps`, `"precision": "fp16"`, `"rematerialise": "im2col"`, a one-buffer optimizer such as `"lion"`, a run without `ema`.

| Decision of phase 13 on the inspector | Chosen | Reason |
| --- | --- | --- |
| Command line | Two verbs, `model` and `training` | A training file names its model, so `<model.json> [train.json]` would state the model twice and need a refusal for a mismatch |
| How the graph and the plan are obtained | `prepare_run` on the host backend, read back through `RunBuild` | The report is the build `sushiai train` makes, with no second copy of the trace or of the planning; the price is that the dry run allocates on the host what the run allocates on its device (backlog B-241) |
| Trainable and frozen counts | Parameters and buffers | The counts follow the freeze rules of the file when the report reads them (ADAPTATION phase 1) |
| MACs and FLOPs | Not reported | The graph holds no cost of an operation; an estimate needs one cost function an operation (backlog B-240) |
| `--audit-data` | Not a flag of the inspector | `sushiai audit` reads the data as its own program ([DATASETS/AUGMENTATION.md](../DATASETS/AUGMENTATION.md), phase 16), so a dry run stays a measure of the model, the graph and the bytes |
| What the total leaves out | The dataset's tensors, the inputs of a batch, and the loss and outputs a step keeps outside its arenas | The planner packs only what one step owns, and a dataset reports no bytes |

**LR range test (`Train::LRFinder`, `sushiai lr-find`).** The rate climbs geometrically from `min_rate` (`1e-7`) to `max_rate` (10) over `steps` (100) updates. Each update's loss enters an exponential average (0.98) that is divided by `1 - 0.98^k`, and the sweep ends early at a loss that is not finite or once the smoothed loss passes `stop_factor` (4) times its lowest value. The suggestion is the rate at which the smoothed loss fell fastest per unit of `ln rate`, or a tenth of the rate of the lowest loss when that is smaller.

| Decision of phase 13 on the range test | Chosen | Reason |
| --- | --- | --- |
| Scratch copy of the state | `TensorSnapshot` and `RunStateSnapshot` copy the state tensors and the run state of every keeper to host memory; the sweep trains the live tensors and the finder writes the copies back, also when a step failed | The compiled step is bound to the tensors of its pool, so a second `ModelState` would need a second compile. The live state keeps the compile count at 1 |
| What runs an update | The interface `SweepStep::run(rate)`; `TrainerSweepStep` implements it over a `Trainer` | The sweep and the finder name no trainer, so they are tested with scripted losses, and another kind of step is another class |
| Accumulation | One sweep step is one update: `accumulation_steps` batches and then `apply_update()`, with the mean loss | The rate that suits a run depends on the gradient the run applies |
| Where the options live | Flags of `sushiai lr-find`, not keys of the training file | A range test is no part of a run, and the file's schema and version stay as they are |
| What `lr-find` builds | The file through `prepare_run`, without `ema`, `validation`, the watchers, the sinks and the checkpoints; a `resume` becomes the `weights` with a fresh optimizer | Building a lifecycle opens the sink files of the run, and a run checkpoint is restored only when every record has its keeper |
| The run count of the step | Not restored | `Graph::CompiledStep` restores a count only before its first run; `lr-find` ends behind its sweep, and the header of `LRFinder` states the limit |
| Files refused | A `cluster` section, and an objective that trains through a run row of its own | A sweep runs on one machine, and the detection rows drive steps that are no `Trainer` (backlog B-239) |

## 8. One loop for every run (phases 15 to 17)

### Why one loop

`run_epoch_loop` in `applications/programs` owns the epochs, the update cycle, the stop request
and the calls at the end of an epoch. Detection training had two loops of its own inside
`vision/training`, which knew an update callback and nothing else, so every feature of the
lifecycle would have been written three times.

### The design

A detection head family is a `DetectionFamily`, and `run_detection` fills `EpochSteps` from it,
so `run_epochs` is the only loop of the programs.

| `EpochSteps` hook | Anchor run | Anchor-free run |
| --- | --- | --- |
| `enter_epoch` | `Data::begin_epoch` | `Data::begin_epoch`, then the one-to-many weight of the epoch over the whole run's horizon |
| `set_rate` | the schedule, supplied by `run_epochs` | the same |
| `run_step` | read the batch, `truth_from_roles`, the family's `run_batch`, feed the spike guard | the same |
| `apply_update` | the family's, set when `grad_accum_steps` is above 1 | the same |
| `report`, `after_update`, `after_epoch` | the progress line, the checkpoint policy, the lifecycle | the same |

The checks of a dataset against the model run before the first batch. A thaw and a resume come
with the loop, since `from_epoch`, `to_epoch` and `first_batch` are its own. The horizon of the
branch weights is read from the run's epoch count, never from the phase being run. The range test
(backlog B-239) can later drive the same detection step through `SweepStep`.

### Accumulation (phase 17)

Both detection steps build their training step through `Train::make_batch_step`, which returns a
`TrainingStep` for one batch per update and a `MicroBatchStep`, which already carried a host
stage between forward and backward, for more. A loss that is a mean over its batch releases the
mean of the gradients and a loss that is a sum releases their sum: a `HeadDeltaRule` states its
`GradientReduction`, best shape a mean and shape ratio a sum, and the anchor-free loss a sum. The
cluster run still updates in every batch (backlog B-227).

### Detection validation (phase 16)

A run row states a `ValidationForm`: the names it measures and the pass it builds.
`ValidationPass` is abstract over one question, what `measure()` returns, and keeps `is_due` and
the evaluation weights:

- the objective form, the fallback run's, evaluates the objective and reports its metrics;
- the detection forms trace the model alone, decode every box above the validation confidence
  with the decoder of `vision/inference` of the family and feed `Vision::Detect::AveragePrecision`,
  whose thresholds span 0.5 to 0.95. They report `map50` and `map50_95`, the names early stopping
  and the checkpoint policy watch in the validation split.

The detection forms are linked with the vision domain, so a build without vision compiles without
them, as every other vision row does.

### Alternatives set aside

- **Teaching the two vision loops the lifecycle.** It copies `run_epoch_loop` twice and every
  later feature three times.
- **Moving `run_epoch_loop` into `layers/train`.** `vision/training` would then call it, but the
  lifecycle files and the signal handler are the program's, so the loop would take them as
  callbacks it has no use for.
