# train

## Owns

The train module turns a model into the graphs a training loop runs. `build_training_graph`
traces a model in training mode, appends the loss of an `Objective` and differentiates it;
`build_probe_graph` traces a forward-only graph with the buffer updates dropped,
`build_evaluation_graph` traces one in evaluation mode, and `build_classifier` wraps
`build_training_graph` for a cross-entropy objective over [batch, features]. `Objective` is the
interface of a loss, of the fill of its target leaves and of its metrics. `loss` returns a
`Result<Graph::ValueID>`: an objective that cannot read the model's outputs refuses with a
status, and a refusal of the builder reaches `add_loss` in `steps.cpp` as the same status. This tier implements
it as `CrossEntropyObjective`, `BinaryCrossEntropyObjective`, `MultiLabelObjective`,
`MeanSquaredErrorObjective`, `AugMixJsdObjective`, `OhemObjective` and `ClassLossObjective`, which
seven classification losses plug into ([`source/class_losses.md`](source/class_losses.md)), and as
`ContrastiveObjective` and `DistillationObjective`, which sections of their own describe.
`SumObjective` is the composite: it owns other objectives and
adds their weighted losses. An `ObjectiveRegistry` holds the types a training file may
name. An objective declares its graph leaves and the
batch roles it reads in `ObjectiveLeaves`. Declaring a role twice and reading a role that was
not declared are broken preconditions that stop the process; `has` tells whether a role was
declared. `match_roles` checks those roles against the ones a
dataset publishes, and `match_input` checks the per-sample shape and the element type of the
input leaf against the input the dataset states. Each objective writes its own leaves in `feed`, on the host, once per batch:
cross-entropy reads `labels` and calls `fill_one_hot`. `TrainingStep` and `EvaluationStep`
compile a graph into a replayable step, and `BufferUpdateRecorder`, which lives in
`core/graph`, records the running-statistic updates behind a training step. `Trainer` copies the inputs of a batch, has the
objective feed its leaves, runs the step, reads the loss and asks the objective for its
`Metrics`; its `fit` runs `options.epochs` passes over a dataset
and returns a `RunReport`. `fit` reads every batch into one `Data::Batch` through
`Data::Dataset::read` and returns the failure of a read as its own. `fit` begins at epoch
index 0 and batch 0 on every call; a caller that resumes a run drives `run_step` itself.

`MicroBatchStep` compiles the same graph without an update and the update as a plan of its own, so
one update reads the mean or the sum of the gradients of several batches; `make_batch_step` picks it
above one batch per update, as `TrainerOptions::accumulation_steps` asks a `Trainer` to.

A `ParameterGroupAssigner` sorts the parameters of a model into the groups an optimizer steps
them by. This tier implements it five times, by role, by name pattern, by block depth, by width
and by the two factors of a LoRA pair, and `read_parameter_groups` builds the one a training file states.

`Trainer::restore_run_count(count)` and `EvaluationStep::restore_run_count(count)` forward to
`Graph::CompiledStep::restore_run_count`, which a resumed run calls once before its first step
with the count the saved run reached. `Trainer::step().run_count()` returns that count plus
the steps since. `Trainer::step_count()` counts the steps of this trainer alone and starts at
0 in a resumed run. `TrainingStep::restore_run_count(count)` restores every part of its step.

## A step that stops for the host

`TrainingStepOptions::host_stage` names the values the host reads and the leaves it writes
inside one step. `TrainingStep::make` then compiles two parts over the one graph and the one
pool: the nodes up to the producer of the last value read, and every other node with the
optimizer and the buffer updates behind them. It refuses, as `InvalidDescription`, a value
read that the graph lacks or that no node produces, and a node of the first part that reads a
leaf the stage writes.

`run(host_work)` replays the first part, calls `host_work()`, and replays the rest; a failure
of the work ends the run before the rest. `run()` replays both parts with nothing between.
`has_host_stage()` tells the two kinds of step apart, `lead()` returns the first part or null,
and `step()` the part that holds the trailing work. A step with no host stage refuses
`run(host_work)` and does not call the work. The values read must be pinned in the memory
plan, as the outputs of a training graph are, or a later node of the first part may reuse
their bytes.

## A weight average behind the update

`bind_ema_slots(state)` lists every float32 and float64 parameter and buffer of a model state as
an `Optim::EMASlot`, in entry order, so an `Optim::WeightEMA` made from the list averages the
running statistics of a normalisation with the weights. `TrainerOptions::after_update` and
`TrainingStepOptions::after_update` take the average as the recorder behind the update. In a
`MicroBatchStep` it is recorded into the plan of the update, so it follows updates and not batches.
`tests/layers/train/test_trainer/test_after_update.cpp` compares the shadow of a weight with the
recurrence over the weight's value after each step.

## One update over several batches

A model whose batch does not fit in memory trains on smaller batches whose gradients are summed.
`MicroBatchStep::make` takes what `TrainingStep::make` takes, with `MicroBatchStepOptions` in
place of `TrainingStepOptions`, and compiles two plans over the one graph and the one pool.

| Plan | Holds | Runs |
| --- | --- | --- |
| `step()`, the plan of a `TrainingStep` made with `OptimizerPlacement::Deferred` | every node of the graph, the write of the loss scale, the sums of `Optim::GradientAccumulator`, the buffer updates | `run()`, once per batch |
| `update_step()`, a `Graph::CompiledStep` over no node | the release of the sums, `before_update`, the optimizer with its screens and its clip, `after_update` | `update()`, once per update |

`MicroBatchStepOptions::reduction` states what the release makes of the sums. `Mean`, the default,
divides by the batches run since the last update, `pending()`, so an update over the two batches an
epoch leaves over is their mean. `Sum` adds them, for a loss that scales with its batch, so N micro
batches of B read the gradient one batch of N times B would. Either way no partial sum is carried
into the next epoch. It returns `InvalidDescription` when no batch has run. The optimizer reads the
gradient tensors of its slots in the update plan as it does in a `TrainingStep`: a parameter group,
a clip norm and a loss scaler behave the same in both. The loss scale of the optimizer's scaler is
written before every batch, so a scale that changed at an update scales the batches after it.
Running statistics blend once per batch, as they do in a step that updates in every run. `make`
refuses an optimizer whose update is not replay invariant. `MicroBatchStepOptions` holds no
placement: the update is always a plan of its own. A host stage in the options splits the plan of a
batch as it splits a `TrainingStep`, and `run(host_work)` runs the work between the two parts.

The update is an `UpdatePlan`: the sums, `before_update`, the optimizer and `after_update`, compiled
over no node. `MicroBatchStepOptions::update` hands a step a plan another step already made, so
several steps, one per input size, sum into one update; such a step records nothing into the update
itself and `make` refuses it with `before_update` or `after_update`. A step given a plan takes the
micro-batch path at one batch per update too, and its caller applies the update behind each batch.

`OptimizerPlacement::Deferred` is the placement behind the plan of a batch: a `TrainingStep`
made with it records no update and steps no optimizer, and refuses `after_update`.

Both steps are `StagedBatchStep`s. A `BatchStep` has `run()` to replay one batch, `update()` and
`pending()` for the batches that wait, `step()` for the plan of the graph, `restore_run_count` and
`optimizer_is_in_plan()`. A `StagedBatchStep` adds `run_staged(work)`, which does host work at the
host stage, and `lead()`, the plan before it. A `TrainingStep` applies its update in `run()`, so its
`pending()` is 0 and its `update()` returns `InvalidDescription`.

`make_batch_step` returns a `TrainingStep` for `BatchStepOptions::batches_per_update` of 1 and a
`MicroBatchStep` above it, which it refuses beside a placement other than `InPlan`, and 0 batches.
A `Trainer` holds what it returns as a `BatchStep`, the two detection steps of `vision/training` as
a `StagedBatchStep`. With several batches per update, `run_step` runs one batch and applies no update,
`apply_update()` applies the update of the batches run since the last one, and
`pending_batches()` counts them. `step()` and `restore_run_count` refer to the plan of a batch,
whose replays draw the random numbers of the graph; the plan of the update draws none, and its
run count starts at 0 in a resumed run.

`BatchStepOptions::sharpness`, set by `TrainerOptions::sharpness`, makes the step a `SamStep`: one
plan perturbs the weights from the gradient at theta, and a second restores them and updates from
the gradient at theta plus epsilon. It refuses more than one batch per update.

`UpdateCycle` counts the batches of an update. `opens_update()` is true before the first batch
of one, where a loop sets the rate, and `closes_update(ends_epoch)` is true behind the batch that
fills the count and behind the last batch of an epoch, where a loop applies the update.
`Trainer::fit` and the epoch loop of the programs both count with it, and
`check_batches_per_update` refuses a count of 0 for both.
`tests/layers/train/test_micro_batch_step.cpp` compares four batches of 8 rows with one batch of
32 under two parameter groups.

## What a run does at the end of an epoch

Five keys of a training file act between the steps of a run and behind its epochs:
`validation`, `early_stopping`, `checkpoint_policy`, `spike_guard` and `metric_sinks`. The config
module reads `validation` and hands the other four on as unread values; `lifecycle_sections.hpp`
reads those four into options. Each unit below does one thing and none of them touches a file or
an engine by itself, so `applications/programs` supplies the streams, the checkpoint writer and
the epoch loop.

| Unit | What it does |
| --- | --- |
| `MetricMean` | Averages the loss and each metric over the steps of an epoch. A metric is divided by the steps that measured it. |
| `ValidationRunner` | Runs every batch of a dataset through one `EvaluationStep`, asks the objective to `measure` each, and returns the mean of each metric. It computes no loss: an evaluation graph has none. |
| `EarlyStopping` | Counts the observations since the best value. `observe` returns whether the value was a new best; `should_stop` is true once `patience` observations passed without one. |
| `CheckpointPolicy` | Decides which files an epoch writes: `last.sushi` every epoch, `best.sushi` at a best value, and `epoch_<n>.sushi` for the best `keep_top_k` epochs, removing the file a better epoch displaces. It writes through a `CheckpointStore`. |
| `SpikeGuard` | Keeps an exponentially weighted mean and variance of the healthy losses and calls a loss a spike when it is not finite or lies more than `sigma_threshold` deviations above the mean. A spike does not enter the moments. `should_stop` is true after `max_consecutive` spikes in a row. |
| `MetricSink` | The interface of one place the records of an epoch go. `JSONLMetricSink` writes one JSON object a line, `CSVMetricSink` one row under a heading. Both write to a stream they are given. |
| `RunMonitor` | Takes the `EpochMetrics` of an epoch, writes the train record and the validation record to every sink, then gives the watched value to the early stopping and to the checkpoint policy, in that order. |

`EarlyStopping` and `CheckpointPolicy` are `Optim::RunStateKeeper`s. Their scalars
(`early_stopping.best`, `.stale`, `.seen`; `checkpoint_policy.best`, `.kept` and one epoch and
value per kept file) go into every run checkpoint, so a resumed run counts on from where the saved
one stood. The monitor feeds the counter before the policy for that reason: the file an epoch
writes holds the counter's state after that epoch. `SpikeGuard` keeps nothing; a resumed run warms
it up again.

A `WatchedMetric` names the value a watcher reads: `loss` or a metric of the objective, in the
`train` or the `validation` split. `check_watched_metric` refuses, before the run starts, the
validation split of a file with no `validation`, the loss of the validation split, and a name the
objective does not measure. An epoch that ran no validation gives a watcher of the validation
split no observation: the early stopping does not count it, and the checkpoint policy writes
`last.sushi` and nothing else. `patience` therefore counts validations, not epochs.

The guard has no action to choose. A step-wise optimizer has already applied the update when the
host reads the loss, so a spike cannot be skipped or rolled back at that point; the guard reports
it and ends a run that keeps diverging.

`K_METRIC_SINK_REGISTRY` holds the sink types, `jsonl` and `csv`. A new sink is a class behind
`MetricSink` and one row. A `SinkStart` tells a sink whether it starts a file or goes on behind
the records an earlier run left, which decides whether the CSV sink writes its heading row.

A record carries the split, the epoch counted over the whole training, the updates the optimizer
has taken, the loss when the split has one, and the mean of each metric. A value that is not
finite is `null` in JSONL and an empty cell in CSV.

## The range test of a learning rate

A range test trains for a few updates while the learning rate climbs from one too small to learn
to one large enough to diverge, and reads a rate for the run off the losses. `LRFinder` runs it
over any `SweepStep` and puts back what the sweep changed.

| Unit | What it does |
| --- | --- |
| `RateSweepOptions`, `check_rate_sweep`, `sweep_rate_at` | State the rates. Step `i` of `n` runs at `min_rate * (max_rate / min_rate)^(i / (n - 1))`, and the two ends are returned exactly. The defaults sweep from `1e-7` to 10 in 100 steps. |
| `LossSmoother` | Keeps `a = d * a + (1 - d) * loss` and returns `a / (1 - d^n)` after `n` losses, so the first loss is its own average. |
| `SweepStep` | The interface of one update at a given rate that returns its loss. |
| `TrainerSweepStep` | Runs a `SweepStep` through a `Trainer`. It sets the rate on the optimizer, reads the next batch, or the `accumulation_steps` batches of an accumulating trainer followed by `apply_update()`, and returns the mean loss. Batches are read in order; behind the last one the next epoch begins at the first. |
| `sweep_rates` | Runs the step at each rate and records a `SweepPoint` of rate, loss and smoothed loss. A loss that is not finite ends the sweep and is no point. A smoothed loss above `stop_factor` times the lowest one so far ends it behind that point, when the lowest is positive. |
| `lowest_point`, `steepest_point`, `suggest_rate` | Read the curve. The steepest point starts the largest fall of the smoothed loss per unit of `ln rate` among the steps up to the lowest point. `base_rate` is the smaller of the steepest rate and a tenth of the lowest rate. Fewer than three points, or a loss that never falls, suggest nothing. |
| `TensorSnapshot`, `RunStateSnapshot` | Copy tensors, and what an `Optim::RunStateKeeper` keeps, to host memory and write them back with `restore()`. |
| `LRFinder` | Takes a snapshot of the state tensors it is given, of the optimizer's run state and of every other keeper, runs `sweep_rates`, and restores all of them and the optimizer's rate, also when a step failed. |

The state a finder is given is every tensor a step writes beside the run state: the parameters
and the buffers of the model. The run count of a trainer's compiled step is not put back, since
`Graph::CompiledStep` restores a count only before its first run. Whatever a step derives from
that count, such as the draws of a dropout layer, differs behind a sweep from a run that was
never swept.

For a composite optimizer the rate swept is its common factor, as `set_learning_rate` defines it
there, and each part keeps its own rate times that factor.

## Calibration

[`source/calibration.md`](source/calibration.md) says what `train/calibration.hpp` computes:
the temperature fit, the negative log-likelihood, the Brier score and the expected calibration
error.

## Depends on

From `CMakeLists.txt`: `PUBLIC_DEPENDS config data dtype failure graph nn optim seam shape` and
`PRIVATE_DEPENDS allocation autograd execution profile`. The module's headers use these:

- `failure`, `dtype`, `shape`, `seam`, `execution`: `Status`, `Result`, `Shape` and `DType`.
- `graph`: the IR, the builder, `TensorPool`, `CompiledStep`, `StepRecorder` and the cast and
  fusion reports.
- `nn`: `NN::Trace`, `NN::ModelState`, `NN::ModelOutputs` and `trace_layer`.
- `optim`: `Optim::Optimizer`, `Optim::ParameterSlot` and `Optim::RunStateKeeper`, which the
  early stopping and the checkpoint policy implement.
- `data`: `Data::Dataset`, `Data::Batch`, `Data::TargetDescription` and the role names.
- `config`: `Config::Value`, the attributes an objective factory receives and the sections the
  lifecycle readers read; `source/jsonl_metric_sink.cpp` writes its lines with `write_json`.
- `allocation` (private): the host copies of `host_copy.hpp`, through which the sources read and
  write device tensors.

`autograd` is linked privately. Only `source/steps.cpp` includes it, through
`autograd/backward.hpp`; no header under `include/` does, so a consumer does not link it. The
headers also include `SushiBLAS/engine/engine.hpp`, `SushiBLAS/tensor/tensor.hpp` and
`SushiRuntime/core/span.hpp`, which reach the module through
`failure`, `dtype`, `shape`, `seam` as external public
dependencies. `profile`, and SushiProfiler with it, is linked privately for the zones of
`trainer.cpp` and `evaluation_step.cpp`; no header includes it.

`Trainer::fit(dataset, first_epoch)` runs the epochs from `first_epoch` to `options.epochs` and
tells the dataset the epoch it begins, so a resumed run reads the order that epoch has. A first epoch
below 0 or above `options.epochs` is `InvalidDescription`, and one equal to `options.epochs` runs
no step. A run that resumes inside an epoch drives `run_step` itself, as the epoch loop of
`applications/programs` does.

## Zones and the step mark

`Trainer::fit` opens the zone `train.fit`, marks one `train.step` period before the read of each
batch, and times `data.read`. `run_step` times `host.feed`, `copy.input`, `device.run`, `host.loss`
and `host.measure`; `EvaluationStep::run` times its copy and its replay as `copy.input` and
`device.run`. `TrainingStep` and `EvaluationStep` name their graphs `train.lead`, `train.step` and
`eval.step`. `ValidationRunner::run` opens the zone `train.validation` around its batches.
`RunReport` and `TrainerOptions` hold no timing: a run's time is read from a
profiling record, as `docs/guides/PROFILING.md` says. `fit` marks no end of the last step; a
caller that wants the last period in a record marks once more.

## Public entry points

The headers sit in `modules/layers/train/include/SushiAI/train/`.

| Header | Declares |
| --- | --- |
| `objective.hpp`, `batch_fed.hpp` | `BatchFed`, `ObjectiveLeaves`, `find_leaf_tensor`, `Objective`, `CrossEntropyObjective`, `make_cross_entropy`, `K_LABEL_SMOOTHING_KEY` |
| `class_loss_objective.hpp`, `class_loss_factories.hpp` | `ClassLossObjective`, `ClassLossParts`, `make_soft_bce`, `make_focal`, `make_varifocal`, `make_logit_adjusted_ce`, `make_symmetric_ce`, `make_generalized_ce` |
| `class_terms.hpp` | `ClassTerms` and its factories: logistic, sigmoid and softmax focal, varifocal, softmax, symmetric and generalised cross entropy |
| `class_targets.hpp`, `single_label_targets.hpp` | `ClassTargets`, `SingleLabelTargets`, `make_single_label_targets`, `make_multi_label_targets`, `make_quality_targets` |
| `class_vector.hpp` | `ClassVector`, `read_class_weights`, `read_class_values`, `K_CLASS_WEIGHTS_KEY` |
| `margin_terms.hpp` | `make_additive_margin_terms`, `make_angular_margin_terms` |
| `row_loss_source.hpp`, `hard_mining.hpp`, `ohem_objective.hpp` | `RowLossSource`, `RowLosses`, `emit_hardest_mean`, `OhemObjective`, `make_ohem`, `K_OHEM_TYPE` |
| `term_weights.hpp`, `scheduled_term_weights.hpp`, `scheduled_sum_factory.hpp` | `TermWeights`, `make_fixed_term_weights`, `WeightRamp`, `ScheduledTermWeights`, `make_scheduled_sum`, `K_SCHEDULED_SUM_TYPE` |
| `objective_epoch.hpp` | `begin_objective_epoch` |
| `in_memory_objective.hpp` | `InMemoryObjective` |
| `metrics.hpp` | `Metric`, `Metrics`, `K_METRIC_CAPACITY`, `K_ACCURACY_METRIC`, `K_PRECISION_METRIC`, `K_RECALL_METRIC`, `K_F1_METRIC`, `K_MEAN_ABSOLUTE_ERROR_METRIC`, `describe_metric_value` |
| `step_view.hpp` | `StepOutput`, `StepView`, `only_output` |
| `batch_role.hpp` | `require_batch_role` |
| `host_values.hpp` | `require_host_reals`, `read_host_reals` |
| `leaf_writes.hpp` | `mark_leaves_unwritten`, `require_leaves_written` |
| `binary_cross_entropy_objective.hpp` | `BinaryCrossEntropyObjective`, `make_binary_cross_entropy`, `K_BINARY_CROSS_ENTROPY_TYPE` |
| `multi_label_objective.hpp` | `MultiLabelObjective`, `make_multi_label`, `K_MULTI_LABEL_TYPE` |
| `mean_squared_error_objective.hpp` | `MeanSquaredErrorObjective`, `make_mean_squared_error`, `K_MEAN_SQUARED_ERROR_TYPE` |
| `augmix_jsd_objective.hpp` | `AugMixJsdObjective`, `make_augmix_jsd`, `K_AUGMIX_JSD_TYPE` |
| `contrastive_objective.hpp` | `ContrastiveObjective`, `make_info_nce`, `make_sig_lip` |
| `distillation_objective.hpp` | `DistillationObjective`, `Divergence`, `make_distillation` |
| `teacher.hpp`, `evaluation_teacher.hpp`, `averaged_teacher.hpp` | `Teacher`, `EvaluationTeacher`, `AveragedTeacher` |
| `teacher_dataset.hpp` | `TeacherDataset` |
| `channel_group.hpp`, `channel_importance.hpp` | `ChannelGroup`, `find_channel_groups`, `magnitude_scores`, `add_taylor_scores` |
| `structured_pruner.hpp`, `pruned_state.hpp` | `keep_channels`, `narrow_model`, `copy_kept_state` |
| `cubic_sparsity.hpp` | `stage_sparsity` |
| `value_histogram.hpp`, `quantization_plan.hpp`, `quantization_calibrator.hpp` | `ValueHistogram`, `read_quantization_plan`, `attach_quantization`, `check_quantization_fitted`, `QuantizationCalibrator` |
| `contrastive_logits.hpp` | `ContrastiveLogits`, `ContrastiveSources`, `ContrastivePairing` |
| `pair_losses.hpp` | `PairLoss`, `emit_info_nce`, `emit_sig_lip` |
| `role_match.hpp` | `match_roles` |
| `dense_losses.hpp` | `emit_sum_of_elements`, `emit_mean_of_elements`, `emit_logistic_terms`, `emit_logistic_loss`, `emit_squared_terms`, `emit_squared_error` |
| `objective_output.hpp` | `K_OUTPUT_KEY`, `K_TARGET_KEY`, `ObjectiveOutput`, `ObjectiveTarget`, `ObjectiveSelection`, `is_selection_key`, `read_selection`, `read_selection_with_keys` |
| `row_mask.hpp` | `K_TYPE_MASK_KEY`, `K_TYPE_MASK_COLUMNS_KEY`, `K_TYPE_MASK_COLUMN_KEY`, `K_TYPE_MASK_WEIGHTS_LEAF`, `RowMask` |
| `kept_rows.hpp` | `KeptRows` |
| `loss_trace.hpp` | `LossTrace` |
| `dense_targets.hpp` | `fill_dense_targets`, `fill_binary_targets` |
| `calibration.hpp` | `fit_temperature`, `mean_negative_log_likelihood`, `expected_calibration_error`, `brier_score`, `K_MIN_TEMPERATURE`, `K_MAX_TEMPERATURE`, `K_TEMPERATURE_LOG_TOLERANCE`, `K_CALIBRATION_BINS` |
| `binary_confusion.hpp` | `BinaryConfusion`, `ColumnOfLogits`, `count_confusion` (over spans of host doubles and the rows of a `KeptRows`), `accuracy_of`, `precision_of`, `recall_of`, `f1_of` |
| `decision_threshold.hpp` | `K_THRESHOLD_KEY`, `K_DEFAULT_THRESHOLD`, `validate_threshold`, `read_threshold`, `logit_of` |
| `objective_context.hpp` | `OutputShape`, `ObjectiveContext`, `list_output_shapes`, `find_output_shape` |
| `objective_registry.hpp` | `ObjectiveFactory`, `ObjectiveEntry`, `ObjectiveRegistry`, `register_objectives`, `make_objective` |
| `sum_objective.hpp` | `K_SUM_TYPE`, `K_SUM_TERMS_KEY`, `K_SUM_TERM_TYPE_KEY`, `K_SUM_TERM_WEIGHT_KEY`, `SumTerm`, `SumObjective`, `make_sum_objective` |
| `training_graph.hpp` | `StepSpec`, `ParameterBinding`, `TrainingGraph` (with its `extra_inputs`) |
| `output_stage.hpp` | `OutputStage` |
| `steps.hpp` | `K_MODEL_INPUT_NAME`, `GraphOptions`, `TracedStep`, `batch_shape`, `retain`, `fill_host_tables`, `build_training_graph`, `build_calibration_graph`, `build_probe_graph`, `build_evaluation_graph`, `build_carrying_graph`, `build_incremental_graph`, `build_classifier` |
| `buffer_update_recorder.hpp` | `bind_buffer_updates`, and `BufferUpdateSlot` and `BufferUpdateRecorder` as names for the `Graph` types of `SushiAI/graph/buffer_update_recorder.hpp` |
| `freeze_rules.hpp` | `FreezeRule`, `read_freeze_rules`, `is_frozen_at`, `check_freeze_rules_used`, `apply_freeze_rules` |
| `freeze_phases.hpp` | `FreezePhase`, `freeze_stage_at`, `plan_freeze_phases`, `add_thaw_warmup` |
| `warmup_section.hpp` | `K_WARMUP_SECTION`, `WarmupOptions`, `read_warmup_section`, `warmup_updates`, `apply_warmup` |
| `carried_run_state.hpp` | `CarriedRunState` |
| `training_step.hpp` | `OptimizerPlacement`, `HostStage`, `TrainingStepOptions`, `TrainingStep` |
| `batch_step.hpp`, `staged_batch_step.hpp` | `BatchStep`, `StagedBatchStep` |
| `micro_batch_step.hpp` | `MicroBatchStepOptions`, `MicroBatchStep` |
| `batch_step_factory.hpp` | `BatchStepOptions`, `make_batch_step` |
| `sam_step.hpp` | `SamStep` |
| `update_plan.hpp` | `UpdatePlanOptions`, `UpdatePlan` |
| `update_cycle.hpp` | `check_batches_per_update`, `UpdateCycle` |
| `ema_slots.hpp` | `bind_ema_slots` |
| `evaluation_step.hpp` | `FeedSpan`, `EvaluationStep` |
| `extra_inputs.hpp` | `NamedFeed`, `extra_feeds` |
| `extra_input_copy.hpp` | `copy_extra_inputs` |
| `feed.hpp`, `batch_feed.hpp` | `check_feed`, `FedLeaves`, `feed_batch` |
| `input_match.hpp` | `describe_input_leaf`, `match_input` |
| `one_hot.hpp` | `fill_one_hot` |
| `parameter_groups.hpp` | `takes_weight_decay`, `nominal_decay_scale`, `unit_axis_of` |
| `adapter_rules.hpp` | `AdapterPlan`, `read_adapter_plan`, `attach_adapters`, `freeze_outside_adapters` |
| `lora_plus_assigner.hpp` | `LoraPlusAssigner` |
| `parameter_group_assigner.hpp` | `GroupAssignment`, `check_group_assignment`, `ParameterGroupAssigner`, `assign_slot_groups` |
| `role_group_assigner.hpp` | `K_ROLE_GROUPS_TYPE`, `K_DECAYED_ROLE_GROUP`, `K_UNDECAYED_ROLE_GROUP`, `RoleGroupAssigner`, `make_role_assigner` |
| `pattern_group_assigner.hpp` | `K_UNMATCHED_GROUP`, `GroupRule`, `check_group_rules`, `PatternGroupAssigner`, `make_pattern_assigner`, `without_warmup_starts` |
| `layer_decay_assigner.hpp` | `K_LAYER_DECAY_GROUPS_TYPE`, `LayerDecayOptions`, `check_layer_decay_options`, `block_index_of`, `LayerDecayAssigner`, `make_layer_decay_assigner` |
| `mup_assigner.hpp` | `K_MUP_GROUPS_TYPE`, `K_MUP_BASE_GROUP`, `K_MUP_HIDDEN_GROUP`, `MuPOptions`, `check_mup_options`, `MuPAssigner`, `make_mup_assigner` |
| `parameter_group_registry.hpp` | `K_PARAMETER_GROUPS_SECTION`, `GroupAssignerFactory`, `GroupAssignerEntry`, `K_GROUP_ASSIGNER_REGISTRY`, `read_parameter_groups` |
| `role_match.hpp` | `match_roles` |
| `metric_goal.hpp` | `MetricGoal`, `parse_metric_goal`, `improves` |
| `metric_mean.hpp` | `MetricMean` |
| `validation_runner.hpp` | `ValidationRunner` |
| `early_stopping.hpp` | `K_EARLY_STOPPING_KEY`, `EarlyStoppingOptions`, `EarlyStopping` |
| `checkpoint_policy.hpp` | `K_CHECKPOINT_POLICY_KEY`, `K_LAST_CHECKPOINT_FILE`, `K_BEST_CHECKPOINT_FILE`, `CheckpointStore`, `CheckpointPolicyOptions`, `KeptCheckpoint`, `CheckpointPolicy` |
| `spike_guard.hpp` | `SpikeGuardOptions`, `LossVerdict`, `SpikeGuard` |
| `metric_sink.hpp` | `K_TRAIN_SPLIT`, `K_VALIDATION_SPLIT`, `K_LOSS_COLUMN`, `SinkStart`, `MetricRecord`, `MetricSink` |
| `jsonl_metric_sink.hpp` | `K_JSONL_SINK_TYPE`, `JSONLMetricSink`, `make_jsonl_metric_sink` |
| `csv_metric_sink.hpp` | `K_CSV_SINK_TYPE`, `CSVMetricSink`, `make_csv_metric_sink` |
| `metric_sink_registry.hpp` | `MetricSinkFactory`, `MetricSinkEntry`, `K_METRIC_SINK_REGISTRY`, `find_metric_sink` |
| `watched_metric.hpp` | `MetricSplit`, `split_name`, `WatchedMetric`, `EpochMetrics`, `check_watched_metric`, `watched_value` |
| `run_monitor.hpp` | `RunMonitor` |
| `rate_sweep.hpp` | `RateSweepOptions`, `check_rate_sweep`, `sweep_rate_at` |
| `loss_curve.hpp` | `SweepPoint`, `LossSmoother`, `RateSuggestion`, `lowest_point`, `steepest_point`, `suggest_rate` |
| `tensor_snapshot.hpp` | `TensorSnapshot` |
| `run_state_snapshot.hpp` | `RunStateSnapshot` |
| `sweep_step.hpp` | `SweepStep` |
| `trainer_sweep_step.hpp` | `TrainerSweepStep` |
| `lr_finder.hpp` | `SweepCurve`, `sweep_rates`, `LRFinder` |
| `lifecycle_sections.hpp` | `K_SPIKE_GUARD_KEY`, `K_METRIC_SINKS_KEY`, `EarlyStoppingSection`, `CheckpointPolicySection`, `MetricSinkSection`, `read_early_stopping_section`, `read_checkpoint_policy_section`, `read_spike_guard_section`, `read_metric_sinks_section` |
| `trainer.hpp` | `bind_parameters`, `bind_step_results`, `TrainerOptions`, `StepMetrics`, `RunReport`, `Trainer` |

## Where a dataset meets a step

`GraphOptions::dtype` names the element type of a step's input leaf. `GraphOptions::seed`, 0 unless
the caller states it, seeds the random sites of a Training trace: the `dropout` and `droppath` rows
and the dropout of an adapter. `build_training_graph` and `build_probe_graph` pass it on.
`GraphOptions::resized_input` lets a batch have another height and width than the model declares.
`GraphOptions::fold_batch_norms` makes `build_evaluation_graph` fold batch normalisations into
their convolutions, inside a block and between two rows of a model alike; the pairs are `TracedStep::folds`, for `NN::apply_norm_folds`.
`GraphOptions::omit_training_results` makes it leave out the results only training reads, as
`Trace::omit_training_results()` asks, once a dropped whole trace has declared their parameters.
`GraphOptions::output_stage` points at an `OutputStage`, which traces nodes behind the model of an
evaluation graph and names what the step publishes in place of the model's outputs. The detection
decoders of `vision/inference` decode their boxes through it.
`describe_input_leaf(graph.value(input))` returns the leaf's extents past the batch axis
and that type as a `Data::InputDescription`, and `match_input(required, dataset)` compares it
with `Data::describe_input(dataset)`. A difference is `Incompatible` and names the dataset
and both sides, for example "publishes its input as int32 [16] per sample, but the step was
compiled for float32 [16] per sample". `Trainer::make` describes its input leaf and
`Trainer::fit` calls `match_input` before `match_roles`, so a dataset of another type is
refused before a batch is read. A loop that drives a `TrainingStep` or an `EvaluationStep`
itself calls the two functions the same way. `check_feed` still compares every batch tensor
with its leaf when a step runs.

## A step that carries state between runs

`build_carrying_graph(model, batch_shape)` traces a model in Evaluation mode through
`NN::Trace::carrying`, and `build_incremental_graph(model, slice_shape)` traces
`model.trace_incremental` the same way. Both return a `TracedStep` whose `fed` lists the
leaves a layer declared beside the model input and whose `carried` lists the values the step
keeps. `build_probe_graph` and `build_evaluation_graph` leave both lists empty.

`EvaluationStep::make` reads the two lists. It names the model input `K_MODEL_INPUT_NAME`,
"inputs", and the fed leaves after it in the order they were declared. For each carried value
it pins the next value, so the planner keeps it past its last reader, and hands a
`BufferUpdateSlot` of the leaf, the next value, momentum 1 and scale 1 to the
`BufferUpdateRecorder` it compiles behind the graph. A run then writes the next value over the
leaf in the kernel that moves the running statistics of a training step.

| Call | Does |
| --- | --- |
| `run(inputs)` | Feeds the model input; `Incompatible` for a step that is fed further leaves |
| `run_in_order(feeds)` | Feeds one tensor per entry of `input_names()`, in that order |
| `run_by_name(feeds)` | Feeds each tensor into the leaf its `NamedFeed` names; a name that is no leaf, a name given twice and a leaf left out are `InvalidDescription` |
| `reset()` | Fills every carried leaf with its initial value; `make` calls it once |
| `carries_state()`, `input_names()`, `input(name)` | Say what the step is fed and keeps |

A step whose lists are empty compiles with no trailing recorder and feeds one leaf, which is
what it did before the lists existed. `make` refuses a fed leaf named "inputs", a carried
value whose next value shares the storage of its leaf, and a pool whose plan packs a next
value.

`tests/layers/train/test_steps.cpp` runs a model that sums `x * gain` across runs.

## Host tables

Every graph builder of `steps.hpp` names the `tables` list of its result as the sink of
`NN::Trace::host_table`, so `TrainingGraph::tables` and `TracedStep::tables` hold the leaves
a layer filled on the host with their values. `fill_host_tables(tables, pool)` copies each
table into its leaf, converting to float32 where the leaf is float32. `bind_parameters`
and `EvaluationStep::make` call it once, after `materialise_leaves` and before the step is
compiled, so a run never writes a table. It returns `Incompatible` for a leaf that is not
float32 or float64 or that holds another count of elements.

## Parameter groups

`takes_weight_decay(role)` is the one statement of which parameters an optimizer decays: a
`Weight` does; a `Bias`, a `Scale` and an `Embedding` do not. `build_training_graph` copies
each parameter's role into its `ParameterBinding`, and `bind_parameters` sets
`Optim::ParameterSlot::decays` from it. A binding built by hand has the role `Weight`. The
optimizer option `decay_all` decays every slot whatever the flag says. `bind_parameters` also
writes the shape of each parameter's value into `Optim::ParameterSlot::original_shape`.

`build_training_graph` copies each parameter's `NN::StateLayout` into
`ParameterBinding::layout` as well, and `unit_axis_of(layout, rank)` turns it into
`Optim::ParameterSlot::unit_axis`: the last axis for a depthwise kernel `[kh, kw, C]`, whose
units are its channels, and axis 0 for every other layout. A binding built by hand has the
layout `Plain`. The gradient transforms of `core/optim` that work by unit read the axis.

A `ParameterGroupAssigner` returns a `GroupAssignment` for the bindings of a model: the
`Optim::ParameterGroup`s and, per binding, the index of its group. `assign_slot_groups` runs an
assigner, checks the assignment, writes each index into the `group_id` of the slot bound from
that binding and returns the groups, which the caller passes to `Optim::make_optimizer` with the
slots. `core/optim` describes what a group does to an update.

| Assigner | Groups | A parameter goes to |
| --- | --- | --- |
| `RoleGroupAssigner` | 0 decays, 1 does not | 0 for a `Weight`, 1 for every other role |
| `PatternGroupAssigner` | 0 changes nothing, then one per rule | The group of the first rule whose pattern its name matches, or 0 |
| `LayerDecayAssigner` | 0 the stem, 1 to L the blocks, L + 1 the rest | The block its name states after the prefix; the stem for a stem pattern |
| `MuPAssigner` | 0 the base rate, 1 the hidden weights | 1 for a `Weight` no `read_in` pattern matches, 0 otherwise |

A pattern is a parameter name in which each `*` stands for any run of characters, dots
included; it matches a whole name, as `Optim::matches_name_pattern` reads it.
`PatternGroupAssigner` refuses a rule that takes no parameter, and the two other assigners
refuse a stem or `read_in` pattern that matches no name, so a misspelt pattern stops the run.

`LayerDecayAssigner` reads the block index `l` from a name such as `layers.3.weight` and, for L
blocks, gives block `l` the scale `decay^(L - l)`, the stem `decay^(L + 1)` and every other
parameter the scale 1. L is the stated `layers`, or the largest index a name states plus one.
`MuPAssigner` gives the hidden weights the scale `1 / width_mult`. The slot of a parameter keeps
the `decays` its role gives it under every assigner, so a bias in a decaying group still takes
no decay.

`read_parameter_groups` reads the `parameter_groups` value of a training file:

| Value | Assigner |
| --- | --- |
| absent | `RoleGroupAssigner` |
| an array of `{"match", "lr_scale", "weight_decay", "decays", "warmup_initial_lr"}` | `PatternGroupAssigner`; `match` is required and a stated `weight_decay` overrides the optimizer's |
| `{"type": "role"}` | `RoleGroupAssigner` |
| `{"type": "llrd", "decay", "prefix", "layers", "stem"}` | `LayerDecayAssigner`; `decay` is required and `prefix` defaults to `layers.` |
| `{"type": "mup", "width_mult", "read_in"}` | `MuPAssigner`; `width_mult` is required |

`K_GROUP_ASSIGNER_REGISTRY` holds the object types, one row each.

`bind_parameters` gives the loss and the sources of the buffer updates their tensors before the
step is compiled. Both are pinned, so the plan leaves them unpacked and a caller may hand them
out, as a replica hands out its results.

`bind_shared_parameters(backend, built, state, pool, primary, primary_pool)` plans a second graph
of the same model, traced at another input size, and binds it to the parameters of the state and
to the gradients and loss scale of `primary`. Its activation and scratch arenas come from
`primary_pool` where they fit, so the two steps never run at once. It returns
`InvalidDescription` for a parameter or a loss scale that `primary` does not hold at the same
shape, which is a model whose parameters follow its input size.

`bind_step_results(built, state, pool)` binds what a step produces and plans no memory: the
state's storage, a zeroed gradient per parameter, the loss and the sources of the buffer
updates, each as its own tensor. It returns the slots as `bind_parameters` does, and stops the
process for a pool that holds a plan. A caller that reads those results and never runs the step,
such as the master of a cluster run, holds no leaf and no intermediate value.
`tests/layers/train/test_steps.cpp` covers the rule and the roles of a traced model.

## Freezing

`read_freeze_rules` reads the `freeze` value of a training file: a list whose entries are
whole-name `*` patterns, or objects `{"match", "until_epoch", "unfreeze_warmup_steps"}`. A
parameter is frozen while a matching rule has no `until_epoch` or the epoch index of the data is
below it; a warmup needs `until_epoch`. `apply_freeze_rules(model, rules, epoch)` sets every
parameter of a model that has been traced once, and refuses a rule that matches no name.
A frozen parameter keeps its binding, which has no gradient, and takes no slot, so the
optimizer, the assigners and the loss scaler see the trainable ones alone. A step with every
parameter frozen is refused.

`plan_freeze_phases` splits a run at each thaw inside it. A caller rebuilds the step at a thaw
and moves the run into it with `CarriedRunState`, which copies the state entries and every
keeper's tensors and scalars to the host and writes them back by name; a tensor only the new
step keeps stays as allocated, so a thawed slot starts with zero moments. `add_thaw_warmup`
moves each thawed slot to a copy of its parameter group whose rate warms up from 0, with no
momentum warmup, from the update count of its thaw epoch.

## Adapters

`read_adapter_plan` reads the `adapters` block and `attach_adapters` attaches its adapter to each
layer a target names, before the model is first traced. After the freeze rules,
`freeze_outside_adapters` freezes every other parameter. `LoraPlusAssigner` moves each `lora_b`
to a copy of its group with the rate scaled by `lora_plus_ratio`.

## Warmup

`read_warmup_section` reads the `warmup` value of a training file,
`{"epochs": 3, "min_updates": 100, "momentum": 0.8}`; one of `epochs` and `min_updates` must be
above 0. `warmup_updates` turns it into updates: `epochs` times the updates of an epoch, rounded,
or `min_updates` when that is more. `apply_warmup` gives every group that many updates from
update 0 and the stated `momentum`, and refuses a group with a `warmup_initial_lr` when the file
states no warmup, which `without_warmup_starts` takes out of the rules for a run that ramps
nothing. From its `warmup_initial_lr`, 0 unless a pattern rule states it, each group's
rate climbs linearly to the scheduled rate; a stated `momentum` climbs to the optimizer's
momentum or `beta1` the same way. `make_optimizer` refuses a momentum warmup for an optimizer
that holds none, SGD at momentum 0.

`nominal_decay_scale(samples_per_update, nominal_batch_size)` of `parameter_groups.hpp` is the
factor a run puts on every group's `decay_scale` for a file that states `nominal_batch_size`.

## The extra inputs of a model

A model that states `extra_inputs()`, as `NN::ModelGraph` does for the `inputs` object of its model
file, reads values beside its input. Each of `build_training_graph`, `build_probe_graph`,
`build_evaluation_graph` and the carrying builders declares one leaf of `[batch, sample...]` for
each of them, after the model input and the leaves of the objective, and hands the list to the trace
(`NN::Trace::provide_inputs`), which the model reads it from. The list is
`TrainingGraph::extra_inputs` or `TracedStep::extra_inputs`. A training graph also requires, in
`leaves.required()`, a role of the name, the sample shape and the element type of each extra input,
so `fit` and a training file's role match refuse a dataset that publishes none. An extra input the
model gathers a table by, as an embedding does with token ids, is required over the rows of the
smallest such table, with `is_counted` false: `match_roles` refuses a larger vocabulary with
`Incompatible`, naming both counts. The graph's diagnostics label the leaf `extra_input`.

The trainer and the evaluation step feed the leaves through one function, `extra_feeds`, which pairs
each leaf with the batch role of its name and fails naming the leaf when the batch lacks it.
`copy_extra_inputs` holds the check and the copy: it calls `extra_feeds`, checks each feed against its
leaf with `check_feed` and records the copy on the `BLASOps` it is given. `Trainer::run_step` and
the replica model of `sushiai train` call it inside the recorded section that copies the model input,
so a refusal drops the recording before any task runs. `EvaluationStep::run_batch(batch)` feeds the
model input from `batch.inputs` and each extra input from its role, then replays; `run` by position
and `run_by_name` take the extra inputs after the model input and the fed leaves of a carrying
trace, and refuse a caller that feeds the model input alone. An extra input may not be named
`inputs`. `tests/layers/train/test_extra_inputs.cpp` covers all of this.

## The objective owns its feed and its metrics

`Trainer` names no role and no task. `Trainer::make(backend, built, pool, objective, optimizer)`
keeps the leaves and the outputs of the `TrainingGraph` and a reference to the objective.
`run_step` then does five things: `check_feed` on the inputs, `objective.feed(batch, leaves,
pool)`, a copy of the inputs, the step, and `objective.measure(view, metrics)` unless
`TrainerOptions::track_metrics` is off. Around the feed it fills every leaf the objective
declared with the NaN pattern `0x7FC0DEAD` (`mark_leaves_unwritten`) and afterwards refuses, as
`InvalidDescription` naming the leaf's role and the index of its first element, a leaf in
which any element still holds it in every byte (`require_leaves_written`, B-111): a feed
that skips a leaf, or writes part of one, would otherwise leave the step reading what an
earlier step wrote. The fill is one copy to the device per leaf, the targets of one batch,
and the check one copy back per leaf. The replica path of the training program,
`TrainingReplicaModel::feed`, calls the same pair around its own `feed`. `fit` matches the dataset against
`leaves.required()`, the roles the objective declared.

| Virtual | Default | Overridden or implemented by |
| --- | --- | --- |
| `BatchFed::feed(batch, leaves, pool)` | Not a `BatchFed`: `Objective::feed` returns `Unsupported` | Every objective of this tier; `pixel_cross_entropy`, `dice` and `focal_tversky` of `vision/training`; `next_token` and `expert_balance` of `language/training` |
| `batch_fed()` | This as a `BatchFed`, or null | `InMemoryObjective`, by its script |
| `declare_metric_values(builder, outputs, trace)` | An empty `ModelOutputs`: no value | `pixel_cross_entropy`, `dice` and `anchor_free` of `vision/training`; `sum`, which merges its terms' |
| `measure(step, metrics)` | Success, no metric | The same objectives |
| `metric_names()` | An empty span: no name stated | The four objectives of this tier and `sum` |

`InMemoryObjective` stands in for an `Objective` in most tests, so they subclass none. Its
scripts set the leaves it declares (`script_leaf`, `script_input_leaf`), the roles it requires,
the loss (a value, a failure or an emitter), the leaves its feed fills (a leaf no fill names is
skipped), a feed failure, `is_fed_by_batch`, the metrics `measure` appends and the names
`metric_names` states. `declare_count`, `loss_count`, `feed_count` and `measure_count` say how
often each ran. What is not scripted keeps the default of the base.

`declare_metric_values` lets an objective compute a value on the device that its metrics would
otherwise recompute on the host. `loss` returns a `LossTrace`: the loss value and the named
values the objective chose to keep, so no objective holds state between the two calls.
`build_training_graph` calls the hook once after `loss`, with that trace, and
`build_evaluation_graph(model, shape, objective)` calls it once after the trace with an empty
`LossTrace`, since an evaluation graph has no loss; an objective that reads a kept value
emits it again when the trace lacks it. The values are
kept in `TrainingGraph::metric_values` and `TracedStep::metric_values`, observed so the fusion pass
keeps them and pinned so the planner does not pack them. `Trainer` puts their tensors in
`StepView::values`, and `EvaluationStep::metric_value(name)` returns one. A value sees the model's
outputs, the graph and the trace, never the leaves of the batch. `build_evaluation_graph(model, shape)` with
no objective holds none.

`is_fed_by_batch` is true exactly when `batch_fed()` is not null, so an objective is fed by
`feed` and taken as a term by `SumObjective::make` once it implements `BatchFed`. No second flag
states it.

`feed` looks its leaf up with `find_leaf_tensor` and its role with `require_batch_role`, so a
missing leaf or role is a `Status` that names it. `measure` reads a `StepView`: the batch, the
loss the step computed, the tensor of every output the model published and the tensor of every
value the objective declared with `declare_metric_values`, which `named_value(step, name)` finds
by name. `Metrics` holds up
to eight named numbers in the order they were added; `RunReport::last_metrics` holds those of
the last step and `RunReport::to_string` prints one line each.

The anchor objective of `vision/training` implements no `BatchFed`. Its targets are deltas a host
pass computes between a forward-only run and the training run, so no function of the batch
alone fills them; `AnchorTrainingStep` drives it from the `anchor` run.

A caller that traced with `build_classifier` makes the trainer with a
`CrossEntropyObjective(batch, classes, dtype)` of the same three values, which is the objective
`build_classifier` traced. `RunReport::last_metrics.value_or("accuracy", 0.0)` reads the
accuracy of the last step.

## The composite objective

`SumObjective` owns a list of `SumTerm`, an objective and a weight each, and is itself an
`Objective`, so `Trainer` and `build_training_graph` take it as any other.

| Call | What the composite does |
| --- | --- |
| `declare` | Has term `i` declare into its own `ObjectiveLeaves`, then records each leaf as `term<i>.<role>` and each required role as it is |
| `loss` | Gives each term the leaves under its prefix, by the term's own role names; views each loss as `[1]`, emits `SCALE` by the weight unless it is exactly 1, and `ADD`s them in order; the trace holds the sum and, per term, the term's own trace |
| `feed` | Calls `feed` of each term, in order, with the leaves under its prefix; the first refusal ends the call |
| `measure` | Calls `measure` of each term, in order, except a term whose `metric_names()` are all appended already; of two metrics of one name the first term's is kept and the other dropped |
| `declare_metric_values` | Merges the values of each term, in order, each over its own trace; of two values of one name the first term's is kept, and the node of the other stays in the graph unobserved |
| `metric_names` | The names of every term once, in order; empty when a term states none |
| `is_fed_by_batch` | `true`: it is a `BatchFed` |

`SumObjective::make` refuses an empty list, a weight that is not finite or is below zero, a list
whose weights are all 0, and a
term whose `is_fed_by_batch()` is false, with the term's position and name: the anchor objective
is fed by `AnchorTrainingStep` between two runs, and no `feed` of a composite can do that.

A training file states it as

```json
{ "type": "sum", "terms": [ { "type": "pixel_cross_entropy", "weight": 1.0 },
                            { "type": "dice", "weight": 0.5, "ignore_index": 255 } ] }
```

`make_sum_objective` reads `terms` alone. A term states `type`, may state `weight`, 1 when
absent, and hands every other key to the factory of its type, built by `make_objective` over
`ObjectiveContext::registry` with the same context. A term is named `<context> 'terms' entry
<i>` in a refusal. A term may be a `sum`; its leaves then carry both prefixes.

A weight of 0 is allowed: the term adds nothing to the loss and its gradient is 0, but it is
fed and measured like the others, so a term may stand for its metrics alone, such as a usage
metric with no balance term. A sum of terms that are all 0 would train nothing and is refused.

`Objective::metric_names()` names the metrics `measure` appends before it runs. A sum does not
measure a term whose names are all appended already, so `pixel_cross_entropy` and `dice`, which
both read every score for `mean_iou`, compute it once. A term that states no name, the default,
and a term with one name not yet appended are measured whole, and a repeated name is dropped as
before.

Costs. `loss` and `feed` build one `ObjectiveLeaves` per term per call, a short vector of
names. The merged set holds at most `K_METRIC_CAPACITY` metrics.
`build_training_graph` sets `StepSpec::targets` from a leaf named `targets`; a composite has
none under that name, so the field stays unset, as it does for `dice`.

`tests/layers/train/test_trainer/test_metric_values.cpp` covers the hook: the default, the values of a
training and an evaluation graph, a failure, the merge of a sum and the hand-over to `measure`.
`tests/layers/train/test_loss_trace.cpp` covers the trace: its values, its duplicate refusal, and the
empty trace a missing term answers.
`tests/layers/train/test_sum_objective.cpp` covers the terms, the prefixes, the emitted nodes, the merge and
the factory. `tests/vision/training/test_pixel_cross_entropy_objective.cpp` runs a step over
`pixel_cross_entropy` plus half of `dice` and compares the loss and its gradient with the host.

## The objectives over one [N, columns] output

| Type | Output | Role | Loss | Metrics |
| --- | --- | --- | --- | --- |
| `binary_cross_entropy` | `[N, 1]` logits | `labels`, float32 `[N, 1]`, 0 or 1 | `emit_logistic_loss` | `accuracy`, `precision`, `recall` |
| `multi_label` | `[N, C]` logits | `labels`, float32 `[N, C]`, 0 or 1 | `emit_logistic_loss` | `f1`, the mean of each class's F1 |
| `mean_squared_error` | `[N, K]` values | `values`, float32 `[N, K]` | `emit_squared_error` | `mean_absolute_error` |

`emit_logistic_loss` emits `max(x, 0) - x * y + log(1 + exp(-|x|))` per element as `RELU`,
`MUL`, `ABS`, `SCALE` by -1, `SOFTPLUS`, `SUB` and `ADD`, then the mean. The exponential reads
a value at or below zero, so a logit of any magnitude gives a finite loss. Every operation it
uses had a backward rule and a lowering already. `emit_mean_of_elements` reshapes to
`[elements, 1]`, sums the column with `SUM_ROWS` and scales by `1 / elements`.

The two logit objectives read one optional key, `threshold`, a probability above 0 and below
1 that defaults to 0.5. A logit reads as 1 where it is at least `logit_of(threshold)`, which
is where its sigmoid is at least the threshold. A ratio with a zero denominator is 0: the
precision of a batch with no predicted 1, the recall of a batch with no true 1, and the F1 of
a class with neither. `fill_binary_targets` refuses a label that is neither 0 nor 1 and leaves
the leaf as it was.

Each factory takes its extents from the output it reads, the only one or the one its `output`
key names (see the next section), and refuses a model that does not publish it, or publishes it
with another rank or another batch. The `loss` of each stops the process when that output is not
the shape the objective was made for; a factory call has already compared the two.

## The output an objective reads and the rows it keeps

`cross_entropy`, `binary_cross_entropy`, `multi_label` and `mean_squared_error` share four
optional keys, read by `read_selection` into an `ObjectiveSelection`:

| Key | Value | Effect |
| --- | --- | --- |
| `output` | the name of a model output | The objective reads that port. Without it, it reads the model's only output and refuses a model of several. |
| `sample_weight` | `true` | Each row's loss term is scaled by the batch role `sample_weight`, float32 `[N]`, finite and not negative. |
| `type_mask` | `true`, or `{"columns": k, "column": c}` | The loss keeps the rows a batch role marks with 1. `true` reads the role `type_mask` as float32 `[N]`; the object reads it as `[N, k]` and uses column `c`, 0 when absent. |
| `target` | the name of a batch role | The objective requires, feeds and measures against that role in place of its own: `labels` for `cross_entropy`, `binary_cross_entropy` and `multi_label`, `values` for `mean_squared_error`. The role keeps the shape and element type the objective gives its own. |

`ObjectiveTarget` holds the name of the `target` role and returns it, or the role the objective is
written for, from `role_or`; each of the four objectives reads it in `declare`, `feed` and `measure`,
so one batch can carry the targets of several objectives under several roles. When the data states no
class count, the `cross_entropy` factory takes its classes from the width of the output it names.
Each of the four declares the sample shape of its target role from the width of the output it reads:
`[1]` for `binary_cross_entropy`, `[C]` for `multi_label`, `[K]` for `mean_squared_error`, and `[]`
with the class count `C` for `cross_entropy`, whose labels are class indices. `match_roles` compares
that shape exactly.

`ObjectiveOutput` resolves the selected port in the graph (`ModelOutputs`), in a step that has
run (`StepView`) and in the context a factory sees (`ObjectiveContext`), so `loss`, `measure`
and the factory read one rule. The metrics of an objective read the selected output as well. A
model that publishes several outputs trains through an objective only when it names one.

`RowMask` turns the mask into a leaf, `type_mask_weights`, of the shape of the loss terms,
`[N, width]`. `feed` writes `1 / kept` into every element of a kept row and 0 into a dropped
row, `kept` being the count of rows with a mask of 1, or 1 when there is none. The loss is the
sum of every term times its weight, scaled by `1 / width` for the three element objectives (each
row contributes its mean) and by -1 for `cross_entropy` (each row contributes its negative
log-likelihood). The result is the mean over the kept rows. A batch that drops every row has
weights of 0, so its loss is 0 and its gradient is 0, with no division. A mask value other than
0 or 1 is refused and the leaf keeps its values. With no `type_mask` key no leaf, role or node
is added and the graph is the one the objective emitted before.

The metrics read the mask too: `measure` asks the mask for its `KeptRows` (`kept_rows_of`, which
also refuses a role of another row count than the objective's batch) and counts the kept rows
alone, in the numerator and in the denominator. `accuracy`, `precision`, `recall`, `f1` and
`mean_absolute_error` therefore leave out the rows of another question type, whose labels are
placeholders. A batch that keeps no row gives 0 for each, the value its ratio takes for no
prediction. An off mask keeps every row.

The role is `Data::K_ROLE_TYPE_MASK`, declared in `SushiAI/data/roles.hpp` with the other role
names.

`tests/layers/train/test_objective_output.cpp` covers the selector, the keys, the leaf, the
weights and the loss of the four objectives; `test_row_mask.cpp` covers their metrics.

`cross_entropy` reads the role `soft_labels`, float32 `[N, C]`, when the batch holds it, which is how
MixUp and CutMix reach the loss; its metrics stay on the int32 `labels`. A weighted loss is
`(1/N) Σ wᵢ ℓᵢ`, so weights that average 1 keep the scale of the unweighted loss. Data that
publishes `soft_labels` or `sample_weight` is refused by `match_roles` unless the objective accepts
it, because an objective that ignored either would train on the wrong target without a sign.

`augmix_jsd` is cross-entropy on the clean view plus `lambda` (12) times the Jensen-Shannon
divergence of the three views' predictions. Its rows come in triples, the order a `repeated`
sampler with `copies` 3 produces under AugMix with `keep_first_copy`. It takes no `type_mask` and no
`sample_weight`.

`infonce` and `siglip` compare the unit rows of two `[N, D]` outputs, `output` and
`partner_output`, row i pairing row i; with `"positives": "adjacent"` one output pairs rows 2i and
2i+1, two views of a sample from a `repeated` sampler with 2 copies. The similarity is divided by
`temperature` (0.07), or multiplied by the column a `logit_scale` row publishes, named by
`scale_output`, which the optimizer trains; `siglip` adds `bias` or `bias_output`. `accuracy` is
the share of rows whose positive has the largest logit.

`distillation` pulls the class probabilities to those of a teacher's logits, the role
"teacher_logits"; `TeacherDataset` fills that role from a `Teacher`, as
[Distilling a model](../../../docs/guides/DISTILLING_A_MODEL.md) states.

## The objective registry

An `ObjectiveRegistry` holds rows of a type and a factory, as `Data::DatasetRegistry` and
`NN::NodeRegistry` do. `register_objectives` adds `cross_entropy`, `binary_cross_entropy`,
`multi_label`, `mean_squared_error`, `soft_bce`, `focal`, `varifocal`, `logit_adjusted_ce`,
`symmetric_ce`, `generalized_ce`, `cosine_margin`, `ohem`, `sum`, `scheduled_sum`, `augmix_jsd`,
`infonce`, `siglip` and `distillation`; a domain adds its own rows through its registration module, so this tier
names no objective of a domain.
`make_objective(registry, type, given, attributes, context)` calls the row's factory and returns
its `Result`; an unknown type is `InvalidDescription` with every type the registry holds.

Every factory has one signature and receives an `ObjectiveContext` beside its own section:

| Field | Holds | Read by |
| --- | --- | --- |
| `batch` | Samples per step | Every objective of this tier, `anchor` |
| `classes` | Classes of the data, 0 when it states none | `cross_entropy`; `anchor` compares it with the task |
| `input_classes` | Rows of the embedding that reads the input ids, 0 for a model with none | `next_token` |
| `input_sample` | Shape of one sample entering the model | `anchor` |
| `task` | The `task` object of the model file, null for none | `anchor` |
| `outputs` | Name and extents of each published output, batch first | `binary_cross_entropy`, `multi_label`, `mean_squared_error`, `anchor` |
| `registry` | The registry the factory's row was found in; `make_objective` sets it on a copy | `sum` |

`list_output_shapes(graph, outputs)` fills `outputs` from any trace of the model.
`build_probe_graph` needs no engine, so the shapes are known before an objective is made and
before a tensor is allocated.

`tests/layers/train/test_objective_registry.cpp` and `tests/layers/train/test_objective_context.cpp` cover the registry,
the context a factory receives and the shapes of a probe trace. `tests/layers/train/test_metrics.cpp`,
`test_dense_losses.cpp`, `test_dense_targets.cpp`, `test_binary_confusion.cpp` and
`test_dense_objectives.cpp` cover the units above, and
`tests/layers/train/test_trainer/test_dense_objectives.cpp` compares each loss and metric with a host
computation over the outputs of a step.
