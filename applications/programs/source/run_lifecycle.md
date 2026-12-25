# applications/programs/source/run_lifecycle.hpp


What a run does behind a step and behind an epoch, and how a run ends from outside.

## The life of a run

A training file of version 7 may state `validation`, `early_stopping`, `checkpoint_policy`,
`spike_guard` and `metric_sinks`. `prepare_run` builds a `RunLifecycle` when the file has any of
the five and none otherwise, so a file without them runs as before.
`modules/layers/train/README.md`, section "What a run does at the end of an epoch", describes
the units; the programs add the three parts that touch the outside:

- `ValidationPass` measures the data of `validation` over the state of the run, through the
  `ValidationForm` of the run. The data must read the training batch size. The form of the
  fallback run evaluates the objective, needs the roles it requires and reports its metrics.
  The forms of the `anchor`, `anchor_free` and `yolox` rows decode every box above
  `K_VALIDATION_CONFIDENCE` with the family's decoder and report `map50` and `map50_95`. With
  `use_ema` a pass runs under `Optim::with_evaluation_weights`. A run whose form builds no pass
  refuses `validation`.
- `RunCheckpointStore` is the `Train::CheckpointStore` of the policy. It writes a run checkpoint
  of the state, the optimizer and the keepers at the end of the epoch, creating the folder.
- `RunLifecycle` opens one file per entry of `metric_sinks`, truncating it for a fresh run and
  appending for a resumed one whose file already holds records.

The trainer run and the detection runs call `RunLifecycle::after_step` behind each step and set
`RunLifecycle::after_epoch` as `EpochSteps::after_epoch`. `run_epoch_loop` returns a `LoopEnd`, whose epochs are fewer than the
file's when the early stopping ended the run, and `progress_behind` records where it stood. The
order at the end of an epoch is: validate when due and print the validation line, hand the
progress to the store, write the records, feed the early stopping, then the checkpoint policy.

A spike is logged as a WARN under the programs category with the loss, the mean and the
deviation. After `max_consecutive` spikes in a row the run ends with `InvalidDescription` and
names `clip_norm` and the learning rate as the remedies.

The validation measures no loss, so `early_stopping` and `checkpoint_policy` of a file with
`validation` name a `metric` of the validation split, such as `map50` for a detection run, and
its `mode`, or set `split` to `train`. A watched name is looked up in the split it is read from,
and a sink's columns take the names of both. A run on a cluster drives its own epochs and
refuses a file with any of the five keys as `Unsupported`.

Source: `tests/applications/programs/source/test_run_lifecycle.cpp`,
`tests/applications/programs/source/test_detection_validation_pass.cpp`

## Ending a run from outside

`run_epoch_loop` asks the `StopRequest` of the `PreparedRun` once behind each update. A request
ends the loop there, with the batch a resumed run reads next in its `LoopEnd`; when the update
closed an epoch, the epoch's end runs first. The driver then prints
`interrupted: a resumed run goes on at batch B of epoch E` and writes `checkpoint` as every run
does, with that progress. `train.cpp` builds a `SignalStopRequest` for a file that states
`"save_on_signal": true`: it holds SIGINT and SIGTERM, a first signal sets the request, a second
ends the process, and the program exits with 130. The key needs `checkpoint`. The detection
runs ask the request as the trainer run does. A run on a cluster never asks one, and a file
that states `save_on_signal` with a `cluster` section is refused as `Unsupported`.

Source: `tests/applications/programs/source/test_training_program.cpp`
