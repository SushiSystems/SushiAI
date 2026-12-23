# tests/layers/train/test_batch_step_factory.cpp


Suites: `Medium_BatchStepFactory`, `Small_BatchStepFactory`.

Tests `Train::make_batch_step` of `batch_step_factory.hpp` over a classifier of one linear layer
with every parameter and input at zero: the cases read the optimizer's step count and the step's
pending batches, never a value.

## TheStepOfOneBatchPerUpdateUpdatesInItsRun

With the default of one batch per update a `run()` leaves the optimizer one step on and no batch
pending.

## TheStepOfTwoBatchesPerUpdateWaitsForItsUpdate

With two batches per update the first `run()` steps nothing and leaves one batch pending.
`test_micro_batch_step.md` covers what the update behind the batches applies.

## NoBatchPerUpdateIsRefused

A count of 0 is `InvalidDescription`.

## SeveralBatchesBesideAnotherPlacementAreRefused

Two batches per update with `OptimizerPlacement::PerStep` are `InvalidDescription` naming
`InPlan`, since the update is then a plan of its own.

## OnlyAStepWithoutSharpnessCanShareAnUpdate

Options without `sharpness` can share an update plan; with it they cannot, since a `SamStep`
applies its own.
