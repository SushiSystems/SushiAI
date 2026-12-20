# tests/applications/programs/source/test_training_program.cpp

Suites: `Medium_TrainingProgram`, in `sushiai_programs_tests`.

Runs the `anchor` row of the run table over a fixture through `run_training_file` of
`training_program.hpp`. `train.cpp` keeps only its arguments and its exit code, so a change to the
assembly reaches this test.

The fixture is `tests/applications/programs/fixtures/tiny_yolo/`: a model file of two
convolutions with one head of two anchors and two classes over a 16 by 16 input, and a
YOLO-layout dataset of four 16 by 16 PNG images with one or two labelled boxes each, under
`images/train` and `labels/train`. The tests read it in place through `SA_TEST_FIXTURE_DIR` and
write only the checkpoint, under a scratch folder or file. `tiny_yolo_files.hpp` builds the training
file and the evaluation file the cases of this file and of `test_inference_program.cpp` share.

## TheAnchorRowTakesTwoOptimizerSteps

One epoch of two batches of two images is two updates. The optimizer has taken 2 steps.

## TheAnchorRowCompilesOnce

The run reports one compile, and the output prints "compiles: 1".

## TheAnchorRowWritesItsCheckpoint

The checkpoint file the training file names exists after the run.

## TheAnchorRowPrintsNoZeroScalarCount

Neither the header nor the checkpoint line counts zero learnable scalars.

## TheRunCreatesTheFolderOfItsCheckpoint

The checkpoint is named two folders deep under a scratch folder that does not hold them yet. The
run trains, and the checkpoint file exists afterwards.

## ACheckpointFolderUnderAFileIsRefusedBeforeTheRunTrains

The checkpoint is named below a regular file, so its folder cannot be created. The run fails with
`InvalidFile`, the message holds "could not create" and "the folder of the checkpoint", and the run
has printed nothing, so it failed before the header.

## AFileWithoutACheckpointTrainsItsSteps

A file whose `checkpoint` is cleared still trains two steps.

## AFileWithoutACheckpointPrintsNoWroteLine

A file whose `checkpoint` is cleared prints no "wrote " line.

## AnFp16FileOfVersionSevenCompilesOnce

The tiny run's training file at version 7 (`rings` in two batches of 8, `adamw`, two epochs) with
`"precision": "fp16"` trains, reports a compile count of 1 and prints the line
`Precision  : fp16, loss scale from 65536`.

## averaging_spec, bytes_of

`averaging_spec` returns the tiny run's file at version 7 with
`"ema": {"decay": D, "warmup_tau": 0}` and `"averaged_weights": "<path>"`, where D is 0.5 unless
a case states another. `bytes_of` returns the bytes of a file.

## AFileWithAnAverageWritesItsAveragedWeights

The run succeeds, the file of the average exists and the output holds "(averaged weights)".

## AFileWithAnAveragePrintsItInItsHeader, AFileWithoutAnAveragePrintsNone

The header holds `Average    : exponential, decay 0.5, every 1` for the averaging file and
`Average    : none` for the tiny run's file without the key.

## TheAveragedWeightsFollowTheDecayOfTheFile

Two runs that differ in the decay alone, 0.5 and 0.9, write files of different bytes. Training
does not read the average, so equal bytes would mean the file holds the last weights.

## AResumedRunWritesTheAveragedWeightsOfTheUninterruptedOne

One run of two epochs writes its averaged weights. A run of one epoch writes a run checkpoint, and
a run that resumes from it for one more epoch writes its averaged weights. The two files of
averaged weights hold the same bytes.

## ACheckpointOfARunWithAnAverageIsRefusedWithoutOne

A run without the `ema` key that resumes from the checkpoint of a run with one returns
`Incompatible` and names the record `ema.updates`.

## AnInterruptedRunStandsBehindTheUpdateItWasIn

The tiny run has two batches an epoch. A stop request that says yes at the first ask ends it
behind its first update: the outcome is interrupted, its progress is epoch 0 and batch 1, the
optimizer took one step, and the output holds
`interrupted: a resumed run goes on at batch 1 of epoch 0`.
`stop_from_ask.hpp` holds the request, which counts its asks.

## ARunThatRunsOutIsNotInterrupted

A request that never says yes leaves the outcome uninterrupted and the output without the word
"interrupted".

## AnInterruptedRunResumedWritesTheCheckpointOfTheWholeRun

One run of two epochs writes its checkpoint. A second is stopped behind its first update and
writes its own; a third resumes from that file for two epochs, the rest of epoch 0 and the whole
of epoch 1. The third ends with the optimizer steps of the first run, 4, and its checkpoint holds
the bytes of the first run's: weights, optimizer state and progress.

## TheAnchorRowRefusesAStopRequest

`run_training_file` over the `tiny_yolo` file with a stop request returns `Unsupported`, naming
the anchor-based run, "does not end on a signal" and `'save_on_signal'`. The loop of
`Vision::Training` never asks a request, so a run that took one would not end on it.
