# programs

The five drivers behind `sushiai train`, `sushiai inference`, `sushiai import`,
`sushiai export` and `sushiai tokenize`. The first two read JSON configuration; the third writes
it; the fourth writes it as the files of another framework; the fifth prepares the data of a
language model. None of the first four names a layer type, a dataset type or a foreign format.
[`applications/examples/tiny_decoder/`](../examples/tiny_decoder/README.md) holds the files
of a decoder.
[`applications/examples/yolov7_tiny/`](../examples/yolov7_tiny/README.md) holds a training file
for a detector.
[`applications/examples/heavy_mlp/`](../examples/heavy_mlp/README.md)
and [`applications/examples/mnist_cnn/`](../examples/mnist_cnn/README.md) each hold a
configuration to run
them with, and [`docs/guides/RUNNING_MODELS.md`](../../docs/guides/RUNNING_MODELS.md) documents the schema.

| File | Command |
| --- | --- |
| `train.cpp` | `sushiai train <train.json> [--profile <profile.json>]` |
| `inference.cpp` | `sushiai inference <model.json> <model.sushi> <eval.json or image> [--profile <profile.json>]` |
| `import.cpp` | `sushiai import <format> <files...> --output <directory> [--task <task.json>] [--force]` and `sushiai import weights <model.json> <weights-file> --map <map.json> --output <file.sushi> [--force]` |
| `export.cpp` | `sushiai export <format> <model.json> [<weights.sushi>] --output <directory> [--training <train.json>] [--name <stem>] [--force]` and `sushiai export weights <safetensors\|torch> <model.json> <weights.sushi> --output <file> [--map <map.json>] [--force]` |
| `average.cpp` | `sushiai average <checkpoint.sushi>... --output <file.sushi> [--force]` |
| `lr_find.cpp` | `sushiai lr-find <train.json> [--min-rate <rate>] [--max-rate <rate>] [--steps <count>] [--smoothing <weight>] [--stop-factor <factor>]`; [`docs/guides/FINDING_A_LEARNING_RATE.md`](../../docs/guides/FINDING_A_LEARNING_RATE.md) describes the sweep, what it prints and what it leaves out |
| `inspect.cpp` | `sushiai inspect model <model.json>` and `sushiai inspect training <train.json> [--budget-mib <count>]`; [`docs/guides/INSPECTING_A_RUN.md`](../../docs/guides/INSPECTING_A_RUN.md) describes the listing, the dry run on the host and the budget |
| `sushiai_worker.cpp` | `sushiai_worker <train.json> --master host:port --name <worker> [flags]`, built only when `SA_ENABLE_DISTRIBUTED` is on |
| `tokenize.cpp` | `sushiai tokenize train <corpus> --vocabulary-size <N> --output <vocab.savb>` and `sushiai tokenize encode <corpus> --vocabulary <vocab.savb> --output <corpus.satk>` |

A program ends in one of three ways. A run that succeeds exits with 0. A run that returns a
`Status` prints `sushiai <program> failed: <message>` and a second line, `  kind: <code>`, to
standard error and exits with 1. A check of a handle, a call order or a state prints
`sushiai: fatal: <message>` and aborts. Only `sushiai_worker` catches an exception: it exits
with `WorkerExitCode::InternalError` for one a sibling library throws, because its exit codes are
the ones SushiRuntime's worker agent defines.

| File | Holds |
| --- | --- |
| `registries.hpp`, `registries.cpp` | `Registries`: the node, dataset, objective, run, report, importer and exporter rows a program looks up, and `compose_registries`, which fills them |
| `model_state_entries.hpp`, `model_state_entries.cpp` | `model_state_entries`: builds a model file's graph, traces it once over one sample and lists its parameters and buffers as `NN::StateEntry` through `NN::list_state_entries`, with no engine and no tensor allocated |
| `weights_import.hpp`, `weights_import.cpp` | `WeightsImportRequest`, `WeightsImportReport`, `compose_weight_sources`, which adds one row per weight container, and `import_weights_file`, the logic of `sushiai import weights` |
| `model_export.hpp`, `model_export.cpp` | `ModelExportRequest`, `ModelExportReport` and `export_model_files`, the logic of `sushiai export <format>` |
| `checkpoint_mean.hpp`, `checkpoint_mean.cpp` | `CheckpointMeanRequest`, `read_checkpoint_mean_request` and `write_checkpoint_mean`, the logic of `sushiai average` |
| `weights_export.hpp`, `weights_export.cpp` | `WeightWriterEntry`, `WeightsExportRequest`, `WeightsExportReport`, `compose_weight_writers`, which adds one row per weight format, and `export_weights_file`, the logic of `sushiai export weights` |
| `inference_run.hpp`, `inference_run.cpp` | `PreparedInference`, `InferenceRegistry`, `report_inference` and `print_inference_header`: the report table |
| `training_run.hpp`, `training_run.cpp` | `PreparedRun`, `RunSummary`, `RunRegistry` and `run_training`: the run table; `finished_progress` and `check_start_batch`, which both runs call |
| `epoch_loop.hpp`, `epoch_loop.cpp` | `run_epoch_loop`, the epoch and report loop over an `EpochPlan` and a rate setter, which returns a `LoopEnd`; `run_epochs`, which fills the plan and the setter from a `PreparedRun`; `progress_behind`; the trainer run and the cluster run share them, and `is_reported_epoch`, the cadence the vision run prints at |
| `stop_request.hpp`, `signal_stop_request.hpp`, `signal_stop_request.cpp` | `StopRequest`, the question a run asks behind each update, and `SignalStopRequest`, which answers it from SIGINT and SIGTERM |
| `trainer_run.hpp`, `trainer_run.cpp` | `make_run_trainer`, which builds the `Train::Trainer` of a `PreparedRun`, and `register_runs`, which sets the fallback run over it |
| `run_header_text.hpp`, `run_header_text.cpp` | `describe_update` and `learnable_scalars`, which the headers of `sushiai train` and `sushiai lr-find` print |
| `rate_find_request.hpp`, `rate_find_program.hpp`, each with its `.cpp` | `RateFindRequest` and `read_rate_find_request`, the command line of `sushiai lr-find`; `sweep_spec`, which returns a training file without what a run writes, watches or resumes; `check_rate_find_file`; `find_rate_of_file`, which builds that file through `prepare_run`, drives a `Train::LRFinder` over a `Train::TrainerSweepStep` and returns a `RateFindOutcome`; and `print_rate_find`, the logic of `sushiai lr-find` |
| `inspect_request.hpp`, `model_inspection.hpp`, `training_inspection.hpp`, `run_footprint.hpp`, `footprint_remedies.hpp`, `fusion_summary.hpp`, `byte_text.hpp`, each with its `.cpp` | The logic of `sushiai inspect`: `read_inspect_request`; `inspect_model` and `print_model_inspection`, the table of a model's state; `inspect_training_file`, which prepares the run through `prepare_run` on the backend it is given and runs no step, and `print_training_inspection`; `measure_footprint`, the bytes of a `RunBuild`; `suggest_remedies`, one function a remedy; `count_fused` and `count_declines` over a `Graph::FusionReport`; `byte_text` |
| `run_start.hpp`, `run_start.cpp` | `start_state` and `describe_start`: a run initialised, started from `weights` or resumed, and the `IO::RunProgress` it starts at |
| `profile_arguments.hpp`, `profile_arguments.cpp` | `read_profile_arguments`: takes the `--profile <config>` pair out of a command line, wherever it stands |
| `profile_session.hpp`, `profile_session.cpp` | `check_profile_config`, which checks configuration text without a session, `ProfileSession` and `end_profiled_run`: reads a SushiProfiler configuration, starts a session over the runtime, binds the `train.step` and `inference.batch` timelines and, on `close()`, stops the session and hands the record to its writers; compiled when `SA_ENABLE_PROFILER` is on |
| `profile_session_none.cpp` | `ProfileSession::open` and `check_profile_config` refuse and name `SA_ENABLE_PROFILER`; compiled when it is off |
| `domains.hpp` | `register_vision_domain` and `register_language_domain`, one per domain a build may link |
| `domains_vision.cpp` | `register_vision_domain`: adds the vision rows to the registries and holds nothing else; compiled when `SA_BUILD_VISION` is on |
| `vision_training_runs.hpp`, `anchor_training_run.cpp`, `free_training_run.cpp` | The `anchor` run (`run_anchor`) and the `anchor_free` run (`run_anchor_free`), one file each |
| `detection_reports.hpp`, `detection_report_anchor.cpp`, `detection_report_free.cpp`, `detection_report_yolox.cpp` | The `anchor_detection`, `anchor_free_detection` and `yolox_detection` reports, one file each: each reads its task section, binds the outputs and supplies the decode step |
| `detection_report.hpp`, `detection_report.cpp` | `run_detection_report`, the batch loop the three reports share (read, step, decode, print, mean average precision), and the checks and printing lines they share |
| `domains_vision_none.cpp` | No row; compiled when it is off |
| `domains_language.cpp` | The language rows and the `next_token_generation` report; compiled when `SA_BUILD_LANGUAGE` is on |
| `domains_language_none.cpp` | No row; compiled when it is off |
| `cluster_training.hpp`, `cluster_training.cpp`, `cluster_run.cpp`, `master_cluster.cpp`, `served_kernel.cpp`, `training_replica_model.cpp`, `replica_tensors.cpp`, `worker_arguments.cpp` | Training a cluster section over its replicas and serving a replica; compiled when `SA_ENABLE_DISTRIBUTED` is on |
| `master_cluster.hpp`, `cluster_worker_watch.hpp`, `in_memory_worker_watch.hpp` | The wait for a cluster's workers and its port, `WorkerWatch`: `ClusterWorkerWatch` reads a real cluster and the steady clock, `InMemoryWorkerWatch` lists workers that arrive on a clock it moves itself; compiled when `SA_ENABLE_DISTRIBUTED` is on |
| `training_cluster_section.hpp`, `training_cluster_section.cpp` | `read_training_cluster`: reads the cluster section of a training file and refuses a replica with `if_absent: "local"` while `deterministic` is true; compiled when `SA_ENABLE_DISTRIBUTED` is on |
| `cluster_training_none.cpp` | Refuses a cluster section and names `sa build --distributed`; compiled when it is off |
| `training_program.hpp`, `training_program.cpp` | `run_training_file`, which has two entry points, one over an `ExecutionBackend` (a file with a cluster section is refused) and one over a `RuntimeBackend` (the cluster attaches to its runtime), the second of which `train.cpp` gets from the `RuntimeExecutionBackend` it builds beside its engine, and `TrainingOutcome`: what `sushiai train` does once it holds a parsed training file, from the registries to the checkpoint; `train.cpp` and the anchor test call it |
| `image_input.hpp`, `image_input.cpp`, `image_input_none.cpp` | `is_image_path` and `image_data_document`: the data block that reads one image file with the `image_file` reader; the second file is compiled when `SA_BUILD_VISION` is off and refuses an image |
| `inference_preparation.hpp`, `inference_preparation.cpp` | `prepare_inference`, `InferenceRequest`, `InferenceHooks` and `InferenceBuild`: build the data, the model, the evaluation graph, the state and the compiled forward pass of `sushiai inference` and the `PreparedInference` over them; `run_inference_file` calls it, and the detection tests call it with a fill hook that initialises the weights and a wrap hook that hides a role |
| `run_preparation.hpp`, `run_preparation.cpp` | `prepare_run` and `RunBuild`: build the setup, the rate schedule, the optimizer and the loss scaler of a training file, start the state as the file says and build the `PreparedRun` over them; `run_training_file` calls it, and the vision run tests call it |
| `graph_controls.hpp`, `graph_controls.cpp` | `GraphControls`: reads the `precision`, `fusion` and `rematerialise` of a training file and writes them into the options of a trace; a `TrainingSetup` owns it; see "Precision, fusion and rematerialisation" |
| `row_feed.hpp`, `row_feed.cpp` | `RowFeed`: reads rows of one batch into the leaves of a setup's training graph and copies the inputs; a replica feeds through it |
| `work_sharing_setting.hpp`, `work_sharing_setting.cpp` | `apply_work_sharing` and `engine_work_sharing`: hand a training file's `work_sharing` to an engine; see "Work sharing" |
| `inference_program.hpp`, `inference_program.cpp` | `run_inference_file` and the class-count report of a model without a task: what `sushiai inference` does once it holds the parsed files; `inference.cpp` and the anchor test call it |

The sources in the table compile once, into the library `sushiai_program_shared`. The programs
and the program tests link that library; each program adds only its own main file. A distributed
build compiles the cluster rows into it. `sushiai_train` then trains a
`cluster` section on the master, and `sushiai_worker` serves the replica named by its `--name`
on each worker machine; the other flags go to SushiRuntime's worker. The training file comes
first: `-h`, `--help`, `-V` or `--version` there prints and exits 0, and any other flag there is
refused with the usage line.

Before the first step the master waits until every worker the section names has attached, or
until the attach bound passes, whichever comes first. The bound is the section's
`attach_timeout_ms`, 60000 when absent, raised to the largest `wait_ms` of the section's `wait`
replicas. The master tells the workers apart by the name each sends when it attaches. When the
bound passes with a worker missing whose `if_absent` is `fail`, the run ends with `DeviceFailed`
naming every missing worker; a missing worker under `local` or `wait` lets the run go on, and
its replica goes as its rule says.

`ReplicaSource::fingerprint`, which the master and every worker must agree on, hashes what a
replica's result depends on: the architecture file's bytes, the objective's `type` and its keys,
the data block's `type` and its keys, the run's `seed`, the run index (`K_RUN_INDEX`, 0 for
every run), and the `rows` and `micro_batch` of every replica. It leaves out the optimizer, the
schedule, `epochs`, `weights`, `resume`, `checkpoint`, and the section's `listen`,
`secret_file`, `attach_timeout_ms`, `worker`, `priority`, `if_absent` and `wait_ms`, which only
the master reads or which name where output goes.

`train.cpp` builds the `TrainingSetup` of a run with `SetupScope::Step` and the master of a
cluster run with `SetupScope::Results`. A `Results` setup binds the state, a gradient per
parameter, the loss and the sources of the buffer updates through `Train::bind_step_results`,
plans no memory and holds no optimizer; the replicas run the step, and the master only reads
what comes back. The run is described in
[`docs/guides/RUNNING_MODELS.md`](../../docs/guides/RUNNING_MODELS.md).

The sections below hold the reasoning that the source files cite.

## train.cpp

### The property the file exists to have

The driver is written once and does not change as the library grows. It names no layer type,
no loss, no dataset and no optimizer. Each of those arrives through a registry lookup keyed
by a string out of a JSON file, so adding a layer, a detection loss or a COCO reader is a
table row and a factory function in the library, and `train.cpp` stays as it is. The
`conv2d` layer row of the `NN::NodeRegistry` and the `mnist` row of the `Data::DatasetRegistry`
are rows of that kind.

The property can be checked: search the file for `Linear`, `GELU`, `Conv2d`, `CrossEntropy`,
`AdamW`, `SGD`, `Rings`, `MNIST`, `Sequential`, `Anchor` or `Vision` and there is nothing to
find. If an edit adds one, the driver has stopped being what the config-driven design set out
to build.

### The steps

1. Load the training file and the model file it names, and create the folder of its
   `checkpoint`, so a run that cannot write the checkpoint fails before it trains.
2. Fill the registries and build the dataset of the `data` block.
3. Build the model and trace it once without a loss (`build_probe_graph`), which gives the
   shape of every published output and needs no engine.
4. Fill a `Train::ObjectiveContext`: the batch, the class count of the dataset's `labels` or
   `classes` role (0 when it has neither), the sample shape, the `task` section of the model
   and the output shapes. Build the objective from it through the objective registry.
5. Read the schedule with `Optim::read_rate_schedule`, which refuses a rate stated twice and returns the schedule of any type in `Optim::K_SCHEDULE_REGISTRY` behind `Optim::RateSchedule`; both loops take it.
6. Build the training graph, match the roles the objective reads against the dataset, create
   the state and bind the parameters. The probe graph
   and the training graph take the element type of their input leaf from `input.dtype` of the
   model file, so a model whose first row is an `embedding` states `"dtype": "int32"`. Both
   take `GraphOptions::seed` from the `seed` of the training file through
   `Config::read_run_seed`, and the precision policy, the fusion options and the
   rematerialisation switch from its `GraphControls`.
7. Build the optimizer and, for a run that scales its loss, the `Optim::LossScaler` it screens
   with. Then give the state its starting values with `start_state`: initialised, loaded from
   `weights`, or loaded with the run state from `resume`, which holds the loss scale of a
   scaled run. It fills the `IO::RunProgress` the run starts at. Bind the buffer updates.
8. Hand all of it to the run the objective type names, then write the checkpoint with
   `IO::save_run_checkpoint` and the progress the run returned.

### The run table

An objective that fills its own leaves from a batch trains through `Train::Trainer`, which
replays one compiled step. An anchor update does not fit that loop: it runs a forward-only
pass, computes a delta per head on the host and then replays the training step. The driver
therefore holds no loop. It fills a `PreparedRun` and calls `run_training`, which looks the
objective type up in a `RunRegistry`. A type with a row has a step of its own and the row's
function runs it. Every other type goes to the fallback run, so the table names no objective
the trainer can feed, and a domain adds one by registering the objective alone.

| Objective type | Run | Added by |
| --- | --- | --- |
| `anchor` | `Vision::Training::AnchorTrainingStep` under `run_anchor_training` | `register_vision_domain`, `anchor_training_run.cpp` |
| `anchor_free` | `Vision::Training::FreeTrainingStep` under `run_free_training` | `register_vision_domain`, `free_training_run.cpp` |
| Any other: `cross_entropy`, `binary_cross_entropy`, `multi_label`, `mean_squared_error`, `next_token` | `Train::Trainer::run_step` per batch | `register_runs`, `trainer_run.cpp` |

An objective that keeps the default `Train::Objective::feed` and has no row fails its first
step with `Unsupported`, naming the objective. A registry with no fallback refuses a type
with no row and lists the types that have one.

A run prints its own progress lines and returns a `RunSummary`: the compile count of its
training step and the `IO::RunProgress` it stands at.

### One seed, three graphs

The driver builds every graph a run trains through, so the seed is set in one place. The probe
graph and the training graph are traced in `train.cpp` with the same `GraphOptions`. The
classifier run and the language run (`next_token` trains through the fallback) replay the
training graph. The `anchor` run replays both: its forward-only pass is the probe graph, which
holds the same dropout sites under the same seed. No run traces a training graph of its own.

The objective registry returns a `Train::Objective`, and `AnchorTrainingStep::make` takes a
`Vision::Training::AnchorObjective`. The anchor run calls `build_anchor_objective` with the
same context and section the registry row was given, so it holds the typed objective without a
cast. The two are built from the same values and declare the same leaves. A fresh anchor run, with no `resume` and no `weights`, first adds the stride-derived objectness and class biases of `initialize_anchor_biases` to every head, whichever assignment rule its task states.

### The rate before each update

When the training file has a `schedule`, both runs set the optimizer's rate before every
update with `Optim::apply_step_schedule`, whose iteration is the optimizer's own step count.
The trainer run calls it between the read of a batch and `Trainer::run_step`;
`Train::Trainer` needed no hook, because the loop that calls `run_step` belongs to the run.
`run_anchor_training` does the same inside the vision library.

### Starting weights

`"weights"` in the training file names a `.sushi` file, resolved like `model`. The driver loads
it with `IO::load_checkpoint` in place of `NN::initialize`. The load is strict both ways: a
record the model lacks, an entry the file lacks, and a shape or element type that differs each
stop the run with a status that names the entry. A file without the key initialises as before.

### Resuming a run

`"resume"` names a checkpoint a run of the same model and optimizer wrote. `start_state` loads
it with `IO::load_run_checkpoint`: the model state as `weights` would, the run state of the
optimizer, which is its step count and its momentum buffers or moments, and the
`IO::RunProgress` of the saved run. The step schedule
reads the step count, so the resumed run goes on at the iteration and the rate the saved run
would have had next. A file states `weights` or `resume`; `Config::check_start` refuses both.

A file of version 4 may state `checkpoint_every`. The run then writes the `checkpoint` path in the
middle of the run as well: `checkpoint_after_update` (`training_run.hpp`) asks
`progress_to_checkpoint` after every update, with the epoch and batch of the run and the count of
its updates, and writes through `IO::save_run_checkpoint` the progress that names the epoch and
batch the next update reads. The three loops that train call it: the epoch loop through
`EpochSteps::after_update` and the anchor and anchor-free loops through their `after_update`
option. A run that stops after a periodic write goes on from that file through `resume`, at the
epoch and batch the write names.

`start_state` then calls `IO::check_run_seed`: a checkpoint written under another `seed` than
the training file states is refused with the file and both seeds. The progress it hands back
goes into `PreparedRun::start`, and each run does three things with it before its first
update. `check_start_batch` refuses a batch the dataset lacks. The run restores the run count
of its compiled step, `Trainer::restore_run_count` in the trainer run and
`AnchorTrainingStep::restore_run_count` for both passes of the `anchor` run, so a dropout site
draws the mask of the run index the saved run would have reached. Its first pass calls
`Data::begin_epoch` with the saved epoch index and reads from the saved batch on.

The driver owns the save and the restore because it owns the checkpoint call: it creates the
state and the optimizer, hands both to whichever run the table picks, and writes the file when
the run returns. A run of a domain trains through the same optimizer, so its state is saved
without the run knowing. Every checkpoint the driver writes carries run state; `sushiai
inference` and `"weights"` read the model state of the same file and leave the rest unread.

`epochs` counts the epochs of this run. A run that starts at epoch index `e` reads the epochs
`e` to `e + epochs - 1`, and `finished_progress` records `e + epochs` and batch 0 as where it
stands. The driver writes its checkpoint when the run returns, so the batch it writes is 0
unless a stop request ended the run inside an epoch ("Ending a run from outside"). The first
pass of a run resumed at a batch above 0 is the rest of that epoch, and it counts as one of
its `epochs`. The progress lines number the epochs of this run from 1.

A checkpoint whose run state has no progress records is refused as `resume` and loads as
`weights`; `modules/layers/io/README.md` has the message.

### Why it takes one flag

`applications/examples/source/demo_mlp.cpp` is the flag-driven program, and its flags are a contract the test
suite pins. In `train.cpp` every knob of the run lives in the configuration file, because a knob that
exists in two places drifts. The one flag is `--profile <profile.json>`, which says how to measure
the run and not what the run is. Without it no session opens, no record is written and
`mark_period` does nothing.

With it, `train.cpp` opens a `ProfileSession` right after the engine, so the runtime and the
engine outlive it, and ends it after the run, whether the run succeeded or not. A path that does
not exist, holds bad JSON or an unknown key stops the program before the first step and names the
file. A run that fails still writes its record, and its own failure is what the program reports.
`docs/guides/PROFILING.md` shows a configuration and how to read the record.

### The metric belongs to the objective

The trainer run hands `Train::Trainer::make` the objective the training graph was built with.
`run_step` returns the loss and the `Train::Metrics` the objective measured, and the run
prints every one of them after the loss: `accuracy` for `cross_entropy`, `perplexity` for
`next_token`, nothing for an objective that measures nothing. The run computes no number
itself.

The epoch loop of that run calls `run_step` itself and does not call `fit()`, because it sets
the scheduled rate before each step. The `anchor` run prints the cost `run_anchor_training`
reports for each update.

### Work sharing

A training file of version 6 may state `"work_sharing": "off"`, `"time"` or `"energy"`; without
the key it is `"off"`. `run_training_file` hands it to the backend's engine through
`apply_work_sharing` before it builds anything, and `TrainingReplicaModel::make` hands it to the
fresh engine of each replica. With `"time"` or `"energy"` the runtime cuts every operation that
states a split into parts on the devices of the machine and of live workers, sized for the
shortest step or the least energy; with `"off"` every operation runs whole. The program names no
device and no share: SushiBLAS states the split and SushiRuntime places the parts. The header
prints the setting on its `Sharing` line.

### Precision, fusion and rematerialisation

A training file of version 7 may state three keys that configure the graph of its run.
`GraphControls::read` reads them once, and `TrainingSetup::make` applies them to the probe trace
and the training trace alike.

| Key | Values | Without the key |
| --- | --- | --- |
| `precision` | `"fp32"`, `"fp16"`, or `{"type": ..., "loss_scaling": ...}` | `"fp32"` |
| `fusion` | `true`, `false`, or `{"enabled": ..., "disabled": [...]}` | every fused form on |
| `rematerialise` | `"im2col"` or `"off"` | `"im2col"` |

`"fp16"` runs the cast pass under `Graph::MixedPrecisionPolicy`, which narrows the
compute-bound operations to half and keeps the rest in the type of the model. Such a run scales
its loss unless the file states `"loss_scaling": false`: `prepare_run` builds an
`Optim::LossScaler` over the graph's loss-scale leaf and attaches it to the optimizer before
`start_state`, so a resumed run restores its scale. `loss_scaling` is `true`, `false`, or an
object with any of `initial`, `growth`, `backoff`, `growth_interval`, `minimum` and `maximum`;
`modules/core/optim/README.md` gives their defaults and limits. A step whose gradients overflow
changes no parameter and halves the scale.

`disabled` lists fused forms by the names `Graph::fused_form_name` gives them, such as
`gemm+bias+gelu`. The header prints the precision and the scale the first step runs at on its
`Precision` line, `fp16, loss scale from 65536` for a file that states `"fp16"` alone. The step
is compiled once whatever the three keys state.

A file that scales its loss and has a `cluster` section is `Unsupported`: the replicas of a
cluster hold no scaler. A cluster file that narrows states `"loss_scaling": false`. An optimizer
whose update is recorded as separate operations refuses a scaler, as
`Optimizer::set_loss_scaler` says.

```json
{
    "sushiai_train": 7,
    "model": "model.json",
    "objective": {"type": "cross_entropy"},
    "data": {"type": "rings", "batch_size": 8, "batches": 2, "classes": 4},
    "optimizer": {"type": "adamw", "learning_rate": 3e-3},
    "epochs": 2,
    "precision": {"type": "fp16", "loss_scaling": {"initial": 1024}},
    "fusion": {"disabled": ["gemm+bias+gelu"]},
    "rematerialise": "off"
}
```

Source: `tests/applications/programs/source/test_graph_controls.cpp`,
`tests/applications/programs/source/tiny_run_files.hpp`

### Parameter groups

A training file of version 7 may state `parameter_groups`, the rule that sorts the parameters of
the model into the groups the optimizer steps them by. `prepare_run` reads it with
`Train::read_parameter_groups`, writes the group of each parameter into its slot with
`Train::assign_slot_groups` and hands the groups to `Optim::make_optimizer`.

| `parameter_groups` | The groups |
| --- | --- |
| absent | Weights in one group and every other role in a group that takes no weight decay |
| `[{"match": "backbone.*", "lr_scale": 0.1}, ...]` | One per rule, tried in order; a parameter no rule takes keeps the optimizer's rate and decay |
| `{"type": "llrd", "decay": 0.75}` | One per block: block `l` of `L` steps at `decay^(L - l)` of the rate |
| `{"type": "mup", "width_mult": 4}` | The hidden weights step at `1 / width_mult` of the rate |

A group scales the learning rate the schedule sets, and a rule that states `weight_decay`
replaces the optimizer's for its parameters. A bias, a normalisation scale and an embedding
table take no decay in any group unless the optimizer states `decay_all`. A rule or a pattern
that takes no parameter of the model refuses the run, and the message names it.
`modules/layers/train/README.md`, section "Parameter groups", gives every key of the four forms.

The tiny run's file with one more member:

```json
"parameter_groups": [
    {"match": "*.bias", "lr_scale": 2},
    {"match": "*", "lr_scale": 0.25}
]
```

Source: `tests/applications/programs/source/test_run_preparation.cpp`,
`tests/applications/programs/source/tiny_run_files.hpp`

### One update over several batches

A training file of version 7 may state `grad_accum_steps`, a positive whole number: the batches
one update reads. The trainer run hands it to `Train::TrainerOptions::accumulation_steps`, and
`run_epoch_loop` then drives the loop in runs of that many batches, counted by a
`Train::UpdateCycle`, the counter `Trainer::fit` uses. It sets the scheduled rate
before the first batch of a run, calls `Trainer::run_step` for each batch, and calls
`Trainer::apply_update` after the last one, which applies the mean gradient of the run in one
update. The batches an epoch leaves over form a shorter run of their own, so no sum is carried
into the next epoch.

| With `grad_accum_steps` of N | Counts |
| --- | --- |
| The optimizer's step count, and so the iteration of a `schedule` | updates |
| `checkpoint_every` in `batches` | updates; the progress names the batch after the last one the update read |
| The run count a checkpoint records | batches, since each replay of the graph draws its random numbers |
| The loss a progress line prints | the last batch of the epoch |

A resumed run starts a run of batches at the batch its checkpoint names, which is the first batch
after an update. The header prints `Update     : every batch`, or
`the mean gradient of N batches`. The `anchor` and anchor-free runs and a cluster run apply an
update in every batch: `check_update_per_batch` (`training_run.hpp`) refuses a file that asks
them for more, and the message names `grad_accum_steps`. `modules/layers/train/README.md`, section "One update over several
batches", says how the two plans are compiled.

### A running average of the weights

A training file of version 7 may state `ema`, which `prepare_run` reads with
`Optim::read_ema_section`. The build then owns an `Optim::WeightEMA` over every float parameter
and buffer of the model, listed by `Train::bind_ema_slots`, and made with the loss scaler of the
run as its `Optim::UpdateGate` when it has one. Nothing outside `prepare_run` names the type: the
build hands the average out through the interfaces it implements.
`PreparedRun::after_update` hands it to the run as a `Graph::StepRecorder`:
the trainer run, the `anchor` run and the anchor-free run record it behind their update, so the
average moves inside the compiled step and the compile count stays 1. A file that states `ema` and
a `cluster` section is refused.

`PreparedRun::keepers` lists the average for every checkpoint the run writes, and `start_state`
passes the list to `IO::load_run_checkpoint`. A run checkpoint therefore holds one `ema.<name>`
record per averaged tensor and the count `ema.updates`, and a resumed run goes on with both. A
file with `ema` cannot resume a checkpoint written without it, nor the reverse; the refusal names
the record. A run that does not resume calls `WeightEMA::restart` once its weights are
initialised or loaded, so the average starts at the weights the run starts with.

When the file states `averaged_weights`, a path resolved like `checkpoint`, the driver writes
the averaged weights there after the run: `Optim::with_evaluation_weights` puts the average of
`RunBuild::averaged_weights()` into the model state, `IO::save_checkpoint` writes the state, and
the trained weights are put back, also when the write fails. The file is a model checkpoint, the
kind `"weights"` and `sushiai inference` read. The header prints
`RunBuild::average_description()`: `Average    : none`, `exponential, decay D, every N` or
`uniform, after update S, every N`.
`modules/core/optim/README.md`, section "A running average of the weights", gives every key.

The tiny run's file with two more members:

```json
"ema": {"decay": 0.5, "warmup_tau": 0},
"averaged_weights": "averaged.sushi"
```

Source: `tests/applications/programs/source/test_training_program.cpp`,
`tests/applications/programs/source/tiny_run_files.hpp`

### The life of a run

A training file of version 7 may state `validation`, `early_stopping`, `checkpoint_policy`,
`spike_guard` and `metric_sinks`. `prepare_run` builds a `RunLifecycle` when the file has any of
the five and none otherwise, so a file without them runs as before.
`modules/layers/train/README.md`, section "What a run does at the end of an epoch", describes
the units; the programs add the three parts that touch the outside:

- `ValidationPass` owns the dataset of `validation`, its evaluation graph, its pool and its step
  over the state of the run. The data must read the training batch size and supply the roles the
  objective requires. With `use_ema` it evaluates under `Optim::with_evaluation_weights`.
- `RunCheckpointStore` is the `Train::CheckpointStore` of the policy. It writes a run checkpoint
  of the state, the optimizer and the keepers at the end of the epoch, creating the folder.
- `RunLifecycle` opens one file per entry of `metric_sinks`, truncating it for a fresh run and
  appending for a resumed one whose file already holds records.

The trainer run calls `RunLifecycle::after_step` behind each step and sets it as
`EpochSteps::after_epoch`. `run_epoch_loop` returns a `LoopEnd`, whose epochs are fewer than the
file's when the early stopping ended the run, and `progress_behind` records where it stood. The
order at the end of an epoch is: validate when due and print the validation line, hand the
progress to the store, write the records, feed the early stopping, then the checkpoint policy.

A spike is logged as a WARN under the programs category with the loss, the mean and the
deviation. After `max_consecutive` spikes in a row the run ends with `InvalidDescription` and
names `clip_norm` and the learning rate as the remedies.

The validation measures the metrics of the objective and no loss, so `early_stopping` and
`checkpoint_policy` of a file with `validation` name a `metric` and its `mode`, or set `split`
to `train`. The `anchor` run, the anchor-free run and a run on a cluster drive their own epochs
and refuse a file with any of the five keys as `Unsupported`.

Source: `tests/applications/programs/source/test_run_lifecycle.cpp`

### Ending a run from outside

`run_epoch_loop` asks the `StopRequest` of the `PreparedRun` once behind each update. A request
ends the loop there, with the batch a resumed run reads next in its `LoopEnd`; when the update
closed an epoch, the epoch's end runs first. The driver then prints
`interrupted: a resumed run goes on at batch B of epoch E` and writes `checkpoint` as every run
does, with that progress. `train.cpp` builds a `SignalStopRequest` for a file that states
`"save_on_signal": true`: it holds SIGINT and SIGTERM, a first signal sets the request, a second
ends the process, and the program exits with 130. The key needs `checkpoint`. The `anchor` and
anchor-free runs and a run on a cluster never ask a request and refuse one as `Unsupported`.

Source: `tests/applications/programs/source/test_training_program.cpp`

### The compile-count line

The driver prints `compiles: N` in the shape `sa demo mlp` prints it, because the CTest case
`Medium_App.TrainRunsAndReportsOneCompile` in `tests/CMakeLists.txt` pins the line. `N` is
the compile count of the training step the run returns. The `anchor` run also holds a
forward-only step and fails unless that one was compiled exactly once.

## inference.cpp

### Three positional arguments

The data file is one of the three positional arguments. The architecture file describes a
model and carries no data block, so without the data file there would be nothing to run on.
An optional flag that always errors when omitted would misstate what is optional. The one flag
is `--profile <profile.json>`, which `train.cpp` takes too; it opens a `ProfileSession` over
the run and marks one `inference.batch` period per batch.

Each batch runs through `EvaluationStep::run_batch`, which feeds the model input from the batch and
each extra input of the model from the batch role of its name. A model with extra inputs runs when
the data supplies those roles; a data block that omits one fails with `InvalidDescription` naming
the input.

The third argument may be one image file (`.jpg`, `.jpeg` or `.png`) in place of the data file.
`image_data_document` then builds a data block with the `image_file` reader, a batch of one and
the model's input size and class count, and the detection report lists the detections and scores
nothing (`Comparison::DetectionsOnly`). The class count comes from the task, or from the last layer that states `classes` (the `detect` row of an anchor-free model); a model with neither refuses the image.

### Forward pass only

The driver traces the forward pass and nothing else: no loss, no backward pass, no
optimizer. Inference minimises nothing, so there is no objective, and asking a configuration
for a loss the driver will not use would be asking for a value with no meaning.

Like `train.cpp`, it names no layer type and no dataset type.

### The report table

What the outputs of a model mean depends on its task, so the driver holds one report and looks
the others up. It builds the model, loads the weights, compiles the forward pass and fills a
`PreparedInference`. A model file without a `task` section is reported as a classifier, by
`report_classes` in `inference.cpp`; that path prints what it printed before the table
existed. A model file with a `task` section is reported by the row of `task.type` in an
`InferenceRegistry`. A type with no row is refused with the types that have one.

| `task.type` | Report | Added by |
| --- | --- | --- |
| none | Predicted-class counts and top-1 agreement | `inference.cpp` |
| `anchor_detection` | The detections of every image | `register_vision_domain`, `detection_report_anchor.cpp` |
| `anchor_free_detection` | The detections of every image | `register_vision_domain`, `detection_report_free.cpp` |
| `yolox_detection` | The detections of every image | `register_vision_domain`, `detection_report_yolox.cpp` |
| `next_token_generation` | A prompt and its continuation | `register_language_domain`, `domains_language.cpp` |

The `anchor_detection` row reads the section with `read_anchor_task`, binds each head to the
output it names, decodes every head of a batch with `decode_head` and passes the rows to
`select_nms_detections` under the criterion of the section. It prints one line per detection:
the class, the score and the box as `x1 y1 x2 y2`. A dataset that publishes the `fit` role, as
a detection dataset does, gives the size of each source file and how it sat in the input, and the
box is printed in pixels of that source image, through `Imaging::box_in_source`; the header line
says so. A dataset without the role prints pixels of the network input, the image fitted as the
model's `fit` says. The precision below is always computed in pixels of the input. A detection is
printed when its score is above 0.25, and a box is suppressed above a measure of 0.45; the data
file's `detection` object changes both.

When the data carries a `boxes` role, the row then prints the mean average precision at IoU 0.5
over the split: `truth_from_roles` reads the labels of each batch, `add_batch` feeds them with the
detections to an `AveragePrecision`, and the last line gives `map50`, the box count and the image
count. The metric reads the detections above the confidence floor, 0.001 unless the data file
states another, and not only those above the score threshold: the suppression runs once at the
floor and the printout keeps the rows above the score threshold, which is the same set because a
box is suppressed only by a box of higher score. Truth and detections are both in pixels of the
network input, so the number does not depend on the size of the file on disk. Data without a
`boxes` role prints a line saying the mean was not computed.

The data file may carry a `detection` object next to `data`, read by `load_data_document`. Each
key is optional and an absent one keeps the default of the report; the object is refused in a
training file.

| Key | Range | Default | Sets |
| --- | --- | --- | --- |
| `score_threshold` | [0, 1] | 0.25 | The score a detection must exceed to be printed |
| `suppression_threshold` | (0, 1] | 0.45 | The measure above which the lower-scoring box goes |
| `confidence_floor` | [0, 1] | 0.001 | The score a detection must exceed to count for the precision |

A floor above the score threshold, stated or implied by the defaults, is refused.

The `anchor_free_detection` row reads the section with `read_free_task` and takes the levels,
strides, reg_max, class count and one-to-many port names from `derive_free_model_facts` over
the shapes the step publishes; the section states none of them. `FreeBatchDecoder` turns the
ports of a batch into centre-size boxes in input pixels and the sigmoid of each class logit.
`select_nms_detections` keeps the best class of each anchor, class-aware, at the section's
`suppression_threshold`, and the printout keeps the rows above its `score_threshold`. The
printing and the mean average precision are those of the `anchor_detection` row. The one-to-one
ports are not read.

One image file as the third argument works as for the other detection rows; the class count
then comes from the `classes` of the `detect` row. The anchor-free row prints boxes in pixels of
the network input, because it does not read the `fit` role.

The `yolox_detection` row reads the section with `read_yolox_task` and finds the head by the port
names of `yolox_head_contract.hpp`: the model publishes `level<l>.classes`, `level<l>.boxes` and
`level<l>.objectness` for every level, as outputs of the same names, and a count that is not three
per level is refused. The stride of a level is the input height over the height of its grid, which
must divide both sides alike; the class count is the channel count of `level0.classes`. The row
passes the levels to `select_yolox_detections`, which decodes the centre as `(cell + offset) *
stride` and the size as `exp(raw) * stride`, scores each class as the sigmoid of the objectness
times the sigmoid of the class logit, and suppresses class by class at the `suppression` object of
the section, 0.65 IoU by default. The `detection` object of the data file overrides the score
threshold and the suppression threshold, and the confidence floor works as in the rows above: the
suppression runs at the floor and the printout cuts at the score threshold. The printing, the fit
back to source pixels and the mean average precision are those of the `anchor_detection` row. One
image file as the third argument works as for the other detection rows, so a MOT17 frame is one
image and the command takes no further argument; the class count then comes from the `classes` of
the `decoupled_head` row, because the section states none.

The `next_token_generation` row reads the section with `read_generation_task`. The prompt
reaches it as the data: `eval.json` holds a `prompt` data block, whose `text` the dataset
encodes with the vocabulary file it names, and the row reads batch 0 and the `prompt_length`
role of it. The command takes a data file for every model, and a prompt is the data of a
generation, so no key was added to the parser of `modules/core/config`.

```json
{ "sushiai_data": 1,
  "data": { "type": "prompt", "text": "Once upon a time", "vocabulary": "vocab.savb",
            "window": 256 } }
```

The row refuses a `window` that is not the model's input shape, a model that publishes more
than one output and a vocabulary file that holds more tokens than the model scores. It
resolves the `vocabulary` of the task section against the directory of the model file; the
`vocabulary` of the data block is relative to the working directory, as every path of a data
block is. The two keys name the same file: the data block encodes with it and the report
decodes with it. The row prints the prompt followed by the continuation.

The row picks its generator from a table of two rows by the `cache` of the task section,
which is true when the section leaves it out:

| `cache` | Generator | Runs |
| --- | --- | --- |
| `true` | `Language::Generation::CachedGenerator` | One position per token over a step the row traces with `Train::build_incremental_graph` and compiles into its own pool |
| `false` | `Language::Generation::WindowGenerator` | One forward pass of the window per token over the step of `PreparedInference` |

The report names the generator on its `Generator` line.

`PreparedInference` carries the published outputs and the `ExecutionBackend` beside what it held, since
this row names its one output and allocates what it feeds. It also has two pointers that are
null unless the driver sets them: `built_model`, the `NN::ModelGraph`, and `state`, the loaded
`NN::ModelState`. The cached row traces a second form of the model from the first and binds
it to the second, and returns `Unsupported` when either is null. `inference.cpp` does not set
them yet, so a model whose section does not state `"cache": false` is refused until it does;
the window step it compiles is then unused by the cached row.

The check that a model publishes exactly one output now applies to a model without a task
only. A detector publishes one output per head.

### Two summaries

The driver prints the predicted-class distribution and top-1 agreement with the labels. The
distribution alone cannot tell a perfect model from a random one on class-balanced data,
because both give a uniform spread, so it is printed beside the agreement and not in its
place.

Reading `Batch::labels` names no loss and no objective. Labels are part of the `Dataset`
seam, and top-1 agreement is a property of the data and the output, not of what the model
was trained to minimise. The driver reports it only when the model's output width equals the
dataset's class count. When they differ the two are not comparable, and the driver says so
and prints no number.

## tokenize.cpp

### Two verbs

`train` reads a corpus and writes the vocabulary `Language::Text::train_bpe` learns from it.
`encode` reads a corpus and a vocabulary file and writes a token file. A table of the two
verbs picks the function, and a verb outside it is refused with both names. The driver links
`sushiai_language` and is built only when `SA_BUILD_LANGUAGE` is on. It composes no registry
and creates no engine.

A file that exists at `--output` stops the run before anything is read; `--force` replaces it.

### Memory

`train` holds the whole corpus, since the trainer reads one text: 100 MB for a corpus of
100 MB, and beside it what the trainer keeps, four bytes per byte of a distinct chunk and its
pair table, which `modules/language/text/README.md` states and nobody has measured on such a
corpus.

`encode` reads the corpus through `Language::Text::encode_stream`, one mebibyte at a time, and
holds the ids until it writes them, because `write_token_file` takes all of them at once: the
header of a token file states the count before the ids. That is four bytes per token, and
the vector holds its old and its new storage at once each time it grows. A
corpus of 100 MB is at most 100 million tokens and 400 MB when no merge applies, and about
100 MB at four bytes of text per token. A writer that appends would bound it at the piece; the
token file module has none.

## import.cpp

### What it writes

`sushiai import <format> <files...> --output <directory>` writes `model.json`, `weights.sushi`
and `train.json` into the directory, as
[`docs/design/MODEL_IMPORT/README.md`](../../docs/design/MODEL_IMPORT/README.md) describes. The driver looks
`<format>` up in the `IO::ImporterRegistry` of `Registries`, hands the files to the row, and
passes the `IO::ImportedModel` it gets back to `IO::write_imported_model`. It names no format:
`darknet` is a row `register_vision_domain` adds in `domains_vision.cpp`, and a format with no row is
refused with the formats that have one.

The driver creates no engine. An imported model holds its weights as bytes on the host, and
the weight file is written from those.

### The arguments

Everything before `--output` (or `-o`) that is not a flag is a foreign file, in the order the
format states them. `darknet` takes a `.cfg` and optionally a `.weights`. Without a `.weights`
no weight file is written and `train.json` has no `weights` key, so a run initialises the
model.

`onnx` takes one `.onnx` file. `caffe` takes a `.prototxt` and optionally a `.caffemodel`.

`--task <task.json>` names a JSON object with a string `type`. The driver parses it with
`Config::parse_json_file` and stores it as the task section of the imported model, after the
importer returns and before the files are written. An importer that already wrote a task section
(`darknet`, `ultralytics`) makes the flag an `InvalidDescription` failure: the flag attaches a
section and never replaces one.

A file that already exists in the directory stops the import before anything is written.
`--force` replaces it.

### The notes

After the files, the driver prints a list of notes. An importer adds one for each value of the
foreign files that none of the three files holds; the Darknet importer does so for `batch`,
`subdivisions`, `max_batches` and the augmentation keys. The driver adds one of its own: the
written `train.json` states `"data": null`.

### `import weights`

`sushiai import weights <model.json> <weights-file> --map <map.json> --output <file.sushi>
[--force]` is chosen by `weights` as the first argument; no importer row may take that name. It
fills the state records of a model file you wrote from a weight file and writes the one `.sushi`
file, which the three-file import above does not. `import.cpp` reads the command line and prints
the report, and `import_weights_file` in `weights_import.cpp` does the work:

1. `Config::load_model` reads the model file, and `model_state_entries` builds its graph, traces it
   once and lists the parameters and buffers it declares. The trace takes the shapes from the model
   file; no engine exists and no tensor is allocated.
2. `IO::NameMap::read` reads the map. `compose_weight_sources` builds the container rows, torch and
   safetensors, and `IO::open_weight_file` reads the file and picks the row from its first bytes: a
   zip magic is a PyTorch file, an 8-byte length that fits the file followed by `{` is safetensors.
   A new container adds its row in `compose_weight_sources` and edits no other source.
3. `IO::import_state_weights` matches the two strictly and returns one `IO::ImportedTensor` per
   record, in the model's order. A missing, extra or misshapen tensor fails the command with one
   message naming all of them.
4. `IO::write_imported_weights` writes the file, refusing an existing one unless `--force` is given.

The driver prints the model, weight and map paths, the count of tensors written and dropped, and
the file written. It creates no engine.

### The data block is null

No foreign file names a dataset, and the import invents none. `train.json` carries the `data`
key with the value `null`, so the file shows the key a person has to fill.
`sushiai train` refuses the file as it is: `Config::parse_train` reports that `data` must be
an object and is null, and names the file.

## export.cpp

### What it writes

`sushiai export <format> <model.json> [<weights.sushi>] --output <directory>` writes a model
as the files of another framework, as
[`docs/design/MODEL_IMPORT/EXPORT.md`](../../docs/design/MODEL_IMPORT/EXPORT.md) describes.
`export_model_files` in `model_export.cpp` does the work:

1. `IO::read_model_files` reads the model file, the model-state records of the `.sushi` file
   and the training file of `--training` into one `IO::ImportedModel`.
2. `IO::export_model` looks `<format>` up in the `IO::ExporterRegistry` of `Registries` and
   hands the model to the row. `onnx`, `caffe` and `darknet` are rows `register_vision_domain`
   adds in `domains_vision.cpp`; a format with no row is refused with the formats that have one.
3. `IO::write_exported_model` checks every file before it writes one and writes each through a
   partial file and a rename.

`--name <stem>` sets the stem of every written file, `model` when absent. A file that already
exists in the directory stops the export before anything is written; `--force` replaces it.
The driver prints the format, the inputs, the files written and every note: a value of the
model that none of the written files can state, such as the task section in ONNX. It creates
no engine.

### `export weights`

`sushiai export weights <safetensors|torch> <model.json> <weights.sushi> --output <file>
[--map <map.json>] [--force]` is chosen by `weights` as the first argument; no exporter row may
take that name. `export_weights_file` in `weights_export.cpp` does the work:

1. `IO::read_model_files` reads the model file and the records; `model_state_entries` lists the
   entries of the model, whose layouts say which records are convolution kernels.
2. `IO::NameMap::read` reads the map, the one `import weights` takes; without `--map` every
   name stays. `IO::export_state_weights` moves each kernel to PyTorch's layout, gives each name
   back the prefix of its rename and turns each drop entry into a note.
3. The row of `compose_weight_writers` writes the bytes: `IO::write_safetensors`, or
   `IO::write_torch_state_dict` under the folder of the output's stem and the map's
   `state_dict`. A new format adds its row there and edits no other source.
4. `IO::write_exported_model` writes the file, refusing an existing one unless `--force` is
   given.

## average.cpp

`sushiai average <checkpoint.sushi>... --output <file.sushi> [--force]` writes the uniform mean of
the model states of several checkpoints as one, the averaging of a model soup. The checkpoints may
be the final files of several runs of one model, or the files one run wrote at several points.
`average.cpp` prints the usage and the report. `read_checkpoint_mean_request` in
`checkpoint_mean.cpp` reads the words into a `CheckpointMeanRequest`, and `write_checkpoint_mean`
refuses an output that exists unless `--force` is given, creates the output's folder and calls
`IO::average_checkpoints`.

The driver creates no engine and reads no model file: the first checkpoint fixes the records, and
a checkpoint that differs from it in a record is refused by name. The output holds model state and
no run state, so it is a file for `"weights"` and for `sushiai inference`, and a run cannot resume
from it. `modules/layers/io/README.md`, section "The mean of several checkpoints", says what the
mean does with each element type.

```
sa run sushiai_average -- run_a.sushi run_b.sushi run_c.sushi --output soup.sushi
```

Source: `tests/applications/programs/source/test_checkpoint_mean.cpp`

## Designs

<!-- designs:begin -->
- [LAYERED_EXECUTION](../../docs/design/LAYERED_EXECUTION/README.md): SushiAI's share of the stack's layered execution: it stops using SushiBLAS's engine graph, and it trains one model over the owner's five machines through SushiRuntime's distributed...
<!-- designs:end -->
