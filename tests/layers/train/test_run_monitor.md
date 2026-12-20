# tests/layers/train/test_run_monitor.cpp


Suite: `Small_RunMonitor`.

Tests `Train::RunMonitor` of `run_monitor.hpp` with a sink and a checkpoint store that record what
they are given. The expected records and file names follow from the order the header states: the
train record, the validation record, the early stopping, then the checkpoint policy.

## K_VALIDATED, SeenRecord, RecordingSink, RecordingStore

`K_VALIDATED` is what a validated epoch measured, an accuracy of 0.75. `RecordingSink` keeps the
split, the epoch and the loss of each record as a `SeenRecord`, and returns `InvalidFile` when
`fails` is set. `RecordingStore` keeps the file name of each save and, when given a counter, the
counter's stale count at that save.

## epoch_metrics, validation_accuracy, stopping_of, policy_over

`epoch_metrics` returns an epoch with a number, a training loss and, when asked, the validation
split. `validation_accuracy` names the accuracy of the validation split. `stopping_of` builds a
counter with a patience under `Minimise`. `policy_over` builds a policy that writes `last.sushi`
and `best.sushi` into the folder `run`.

## TheTrainRecordGoesToEverySink

Two sinks each receive one record of the split `train` with epoch 3 and a loss of 2.

## AValidatedEpochWritesAValidationRecordWithoutALoss

A validated epoch gives a sink two records, `train` then `validation`, and the second has no loss.

## AMonitorWithoutAStoppingNeverStops

`should_stop()` is false for a monitor that was given no counter.

## TheStoppingIsGivenTheWatchedValue

A counter with a patience of 1 watches the training loss. Losses of 2 and 3 leave the run going
after the first epoch and end it after the second; the counter's best is 2.

## AnEpochWithoutValidationGivesTheStoppingNoObservation

A counter with a patience of 1 watches the validation accuracy. Two epochs without validation
leave its stale count at 0 and the run going: patience counts validations, not epochs.

## ThePolicyIsGivenTheWatchedValue

A policy under `Maximise` watches the validation accuracy. A validated epoch saves `best.sushi`
and `last.sushi`, and the policy's best is 0.75.

## AnEpochWithoutValidationStillWritesTheLastFile

The same policy at an epoch without validation saves `last.sushi` only and has no best value.

## TheStoppingTakesTheEpochBeforeThePolicyWrites

Both watch the training loss, 2 then 3. The store records the counter's stale count at each save:
0 for `best.sushi` and `last.sushi` of the first epoch and 1 for `last.sushi` of the second. The 1
shows the counter had taken the second epoch before the file was written, so a run resumed from
that file counts it.

## AFailureOfASinkIsReturnedBeforeTheWatchers

A failing sink makes `observe` return its `InvalidFile`, and the policy saves nothing.
