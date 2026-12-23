# tests/layers/train/test_sam_step.cpp

Suite: `Medium_SamStep`.

Tests `Train::SamStep` of `sam_step.hpp` and the SAM branch of `make_batch_step()`. Every case
steps a 6-8-3 classifier over one batch of 8 rows with plain SGD at a rate of 0.1. The reference
reads the gradients of a `Deferred` `TrainingStep` at theta and at theta plus epsilon and applies
the perturbation and the SGD update in double. Parameters are compared within 256 unit roundoffs
of float.

## ARunUpdatesFromTheGradientAtThePerturbedWeights

One run at a radius of 0.5 leaves the parameters where the reference leaves them.

## AnAdaptiveRunPerturbsByTheWeightMagnitudes

The same with ASAM's adaptive perturbation at a radius of 2.

## RepeatedRunsCompileEachPlanOnce

After three runs each of the two plans has compiled once.

## SeveralBatchesPerUpdateAreRefused

`make_batch_step()` asked for SAM and two batches per update fails with `InvalidDescription`.

## APerStepPlacementIsRefused

`SamStep::make()` with a `PerStep` placement fails with `InvalidDescription` and names `InPlan`.
