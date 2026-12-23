# tests/applications/programs/source/test_run_lifecycle.cpp


Suites: `Small_RunLifecycle`, `Medium_RunLifecycle`.

Tests `Apps::RunLifecycle` and, through `run_training_file`, the five
lifecycle keys of a training file over the tiny run: `rings` in two batches of eight rows, a
cross entropy objective that measures `accuracy`, and `adamw`. The medium cases read what the run
left on disk. Each expected count follows from the file: two updates an epoch, one train record
an epoch, one validation record for each epoch that validates.

## K_BATCHES, K_VALIDATION, K_METRIC_NAMES, K_VALIDATION_NAMES

The batches of an epoch, the members of a validation of one batch of rings behind every epoch, the
one metric the objective measures, and a name only a validation pass would report.

## lifecycle_spec, sink_members, lines_of, files_in

`lifecycle_spec` returns the tiny run's file at version 7 with an epoch count and extra members.
`sink_members` returns the members of one JSONL sink. `lines_of` reads a text file into lines and
`files_in` lists the file names of a folder.

## Medium_RunLifecycle, train

The fixture gives each case an engine and a scratch folder named for the case, removed behind it.
`train` runs `run_training_file` with the run's printed lines captured.

## AFileWithNoLifecycleKeyBuildsNone

`RunLifecycle::make` returns null for a file with none of the five keys, so such a run pays
nothing.

## TheLimitOfSpikesInARowEndsTheRun

A spike guard with a limit of 2: the first NaN loss is taken with a warning, the second returns
`InvalidDescription` naming "2 steps in a row", epoch 1 batch 1, and the `'clip_norm'` remedy.

## AWatchedMetricTheObjectiveDoesNotMeasureIsRefused

An early stopping on `recall` is `InvalidDescription` naming the key, the metric and `'accuracy'`,
the one the objective measures.

## AWatchedNameIsLookedUpInTheSplitItIsReadFrom

An early stopping on `map50` of the `validation` split builds when the validation metrics name
`map50`, and is `InvalidDescription` naming the key and the metric when they do not, whatever the
training metrics hold.

## AnUnknownSinkTypeIsRefused

A sink of the type `tensorboard` is `InvalidDescription` naming the key, the type and `'jsonl'`,
and the folder of its path is not created.

## AValidatedRunWritesTwoRecordsAnEpoch

Two epochs with a validation and a sink leave four lines: `train` and `validation` for epoch 1
behind 2 updates, then for epoch 2 behind 4. The validation lines carry `accuracy` and no loss.

## AValidationEverySecondEpochSkipsTheFirst

With `every_epochs` of 2 the file has three lines: the train records of epochs 1 and 2 and the
validation record of epoch 2.

## AnEarlyStoppingEndsTheRunBehindItsPatience

Five epochs with a patience of 1 and a margin of 1000, which no loss can beat: the first epoch is
the best, the second is stale, and the run ends behind epoch 2 with 4 updates.

## ARunResumesFromTheLastFileOfItsPolicy

A run of two epochs with a checkpoint policy writes `last.sushi` and `best.sushi`. A second run
resumes from `last.sushi` with the same policy and ends behind epoch 4 with 8 updates, which shows
the file held the progress, the optimizer and the policy's own state.

## APolicyThatKeepsOneEpochFileLeavesOne

Three epochs with `keep_top_k` of 1 and the two named files off leave exactly one file, an
`epoch_` one: each displaced file was removed.

## AResumedRunAppendsItsRecords

A run of two epochs writes two lines. A run of one epoch resumed from its `last.sushi` appends a
third: epoch 3 behind 6 updates, so a resumed run numbers its epochs and updates from the saved
run and keeps the lines that run wrote.
