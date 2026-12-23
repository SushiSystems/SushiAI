# tests/layers/train/test_micro_batch_step.cpp


Suites: `Medium_MicroBatchStep`.

Tests `Train::MicroBatchStep` of `micro_batch_step.hpp`: batches that sum their gradients, the
update that applies their mean, and what `make` refuses. Every case compiles on the CPU SYCL
device through `EngineTest`, so the file is medium.

The oracle of the two numeric cases is `Train::TrainingStep` over the same rows in one batch.
A mean over 32 rows and the mean of four means over 8 rows add the same terms in two orders, so
the parameters are compared within `K_SUM_ORDER_TOLERANCE`, 256 unit roundoffs of float32: 32 per
sum, through the three chained products of the classifier.

## Classifier, two_groups, growing_scale

`Classifier` holds a Linear, ReLU, Linear classifier of 6 features, 8 hidden units and 3 classes
traced for the batch size `prepare` is given, with its state, pool, slots and an SGD of rate 0.1,
momentum 0.9 and weight decay 0.01. `write_start` writes the same seeded values into the
parameters of every `Classifier`, and puts the slots of the first layer in group 0 and those of
the last in group 1. `two_groups` gives group 0 a weight decay of 0.05 of its own and group 1 a
quarter of the rate. With `loss_scaling`, the graph has a loss scale and the optimizer a
`LossScaler` from `growing_scale`, which doubles the scale after every clean step.

## all_inputs, all_targets, rows_of, feed, parameters

The data is 32 rows of seeded inputs; row r is of class r modulo 3. `feed` writes the rows of one
batch into the input and target leaves, and `parameters` reads every parameter back.

## make_step, run_batches, run_steps, matches, ReplayCounter

`make_step` builds the step under test. `run_batches` feeds and runs consecutive batches of it,
and `run_steps` does the same for the reference step. `matches` compares within the tolerance.
`ReplayCounter` is a `StepRecorder` that records no task and counts the replays behind it.

## FourBatchesOfEightMatchOneBatchOfThirtyTwo

One `TrainingStep` over the 32 rows and four batches of 8 followed by `update()` leave the same
parameters, with the two groups applying their own rate and weight decay in both.

## TwoStepsOfOnePlanUpdateAsOneBatch

A second graph of the same model, bound by `Train::bind_shared_parameters`, has a step that sums
into the `UpdatePlan` of the first. Two batches of 8 on each and one `update()` leave the
parameters of one step over the 32 rows, and the second step's `update()` then returns
`InvalidDescription` with "No batch has run since the last update".

## AScaleThatGrewIsTheScaleOfTheNextBatches

With a loss scale that doubles after every update, two updates of two batches of 8 match two
steps over 16 rows, and the scale ends at four times its start. Batches scaled by the scale of
the update before theirs would be unscaled by twice their scale and move the parameters half as
far.

## ARunAppliesNoUpdate

After one batch every parameter holds its starting value, the optimizer has taken no step and
`pending()` is 1.

## AnUpdateIsOneStepOfTheOptimizer

Three batches and one `update()` leave the optimizer's `step_count()` at 1 and `pending()` at 0.

## AnUpdateBeforeABatchIsRefused

`update()` on a new step returns `InvalidDescription` with "No batch has run".

## EachPlanCompilesOnce

Over two updates of two batches, the plan of a batch has compiled once and run four times, and
the plan of the update has compiled once and run twice.

## TheStepOfABatchHoldsNoUpdate

`optimizer_is_in_plan()` is false, and the optimizer is in a compiled step: the plan of the
update.

## AfterUpdateRunsOncePerUpdate

A recorder given as `after_update` has followed one replay after three batches and one update.

## AnOptimizerThatIsNotReplayInvariantIsRefused

`make` over an AdamW of `UpdateKernel::Separate` returns `InvalidDescription` with "update plan
of a micro-batch step" and "Fused".

## ARestoredRunCountReachesThePlanOfABatch

`restore_run_count(12)` through `Train::BatchStep&` leaves `step().run_count()` at 12 and the run
count of the plan of the update at 0.
