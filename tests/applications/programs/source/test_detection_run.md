# tests/applications/programs/source/test_detection_run.cpp

Suite: `Medium_DetectionRun`.

Tests `run_detection` of `detection_run.hpp` over the prepared run of the tiny_yolo fixture, two
batches of two images per epoch, with a `RecordingFamily` in place of a detection step. The
family counts what the loop asks of it and trains nothing, so the oracle of every case is the
count worked out from the fixture.

## EveryBatchRunsAndEachEpochIsEnteredWithTheHorizon

Two epochs from the data's epoch index 3 run 4 batches, enter the indices 3 and 4 with the
horizon 5, apply no update of their own and report 4 updates, epoch 5 and 4 step runs.

## AResumedRunRestoresItsCountAndReadsFromItsStartBatch

A run that starts at batch 1 with 5 step runs behind it runs one batch and stands at 6.

## AccumulationAppliesAnUpdatePerCycle

With `grad_accum_steps` 2, one epoch of two batches applies one update.

## ARefusedDatasetRunsNoBatch

A family that claims a batch of 3 over data of 2 fails with `Incompatible`, "family was made for
3", and runs no batch.

## AStopRequestEndsTheRunAsInterrupted

A request answered yes from the first update ends the run behind batch 0, interrupted, standing
at batch 1.
