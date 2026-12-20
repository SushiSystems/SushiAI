# tests/layers/train/test_trainer_sweep_step.cpp


Suite: `Medium_TrainerSweepStep`.

Tests `Train::TrainerSweepStep` of `trainer_sweep_step.hpp`, and through it the promise of the
range test as a whole: a finder over a trainer measures the losses a sweep written out by hand
measures.

## SweptRun, make_run

A `SweptRun` owns a fresh engine, the classifier of `build_classifier` over 6 features, 12 hidden
units and 4 classes, an `Optim::SGD` with a rate of `K_OWN_RATE` and a momentum of 0.5, a
`Trainer` and a `SyntheticClassification` of 4 batches of 8 rows. Two runs draw the same initial
weights and the same batches, each on its own engine, as `test_trainer/test_determinism.md` shows
for two trainings.

## hand_sweep, K_HAND_RATES, sweep_by_hand

`hand_sweep` runs five steps from `2^-12` to `2^-4`. The ratio is 256, so the rates worked by
hand are `2^-12`, `2^-10`, `2^-8`, `2^-6` and `2^-4`, held in `K_HAND_RATES`. Its stop factor of
`1e30` lets no loss end the sweep. `sweep_by_hand` sets rate `i`, reads batch `i mod 4`, begins
epoch `i / 4` at every first batch and runs the batch through the trainer.

## TheCurveOfAFinderEqualsASweepRunByHand

One run is swept by an `LRFinder` over a `TrainerSweepStep`; the other is swept by
`sweep_by_hand` over `K_HAND_RATES`. The five losses are equal as doubles and the five rates
equal within four units in the last place. The fifth step reads batch 0 again in both. The
trainer of the finder's run was compiled once.

The losses are compared exactly although a middle rate of the finder may differ from the literal
by a unit in the last place: the optimizer hands the kernel the float32 nearest its rate, and
that float32 is the power of two itself either way.

## ARunBehindAFinderTrainsAsOneThatWasNeverSwept

One run is swept by a finder and then trained for two batches at `K_OWN_RATE`; the other trains
those two batches without a sweep. The two pairs of losses are equal, and the optimizer of the
swept run reports `K_OWN_RATE` behind the finder: the weights, the momentum, the step count and
the rate were put back.

## AStepSetsItsRateAndTakesOneUpdate

One call at a rate of 0.25 leaves the optimizer's rate at 0.25 and both the trainer's and the
optimizer's step count at 1.

## AStepOfAnAccumulatingTrainerRunsItsBatchesAndThenItsUpdate

Both runs sum two batches into one update. Two calls of the step are compared with the same work
by hand: rate, batches 0 and 1, `apply_update()`, then rate, batches 2 and 3, `apply_update()`.
Each call returns the mean of its two losses, no batch is left pending, the trainer has run 4
steps and the optimizer 2.

## ADatasetWithoutBatchesIsRefused

`NoBatches` has the shapes of the runs and no batch. `make` over it is `InvalidDescription` and
names the dataset.
