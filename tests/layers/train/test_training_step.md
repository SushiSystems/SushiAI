# tests/layers/train/test_training_step.cpp


Suites: `Medium_TrainingStep`.

Tests how `Train::TrainingStep` places the optimizer, splits at a host stage, orders the
recorders before and after the update, and counts runs.

Every case compiles a step on the CPU SYCL device through `EngineTest`, so the file is medium.
The refusals of a host stage the graph cannot be cut at, and the refusal of host work by a step
with no host stage, are pinned in `tests/vision/training/test_anchor_training_step.cpp`.

## ClassifierParts

`ClassifierParts` holds a Linear, ReLU, Linear classifier of 6 features, 8 hidden units and 3
classes over a batch of 4, its training graph from `build_classifier`, its state, the pool and
the parameter slots. `prepare` traces, binds and initialises it and sets `ready`.
`host_stage_options` returns options whose host stage reads the logits.

## OrderProbe

`OrderProbe` is a `StepRecorder` that records no task. When it records it notes whether the
optimizer it watches is already in the compiled step, and it counts its `before_replay` and
`after_replay` calls.

Each case keeps the parts in its body and declares the optimizer and the step after them, so the
step is destroyed first and the engine, which the fixture resets after the body, is destroyed
last.

## InPlanRefusesAnOptimizerThatIsNotReplayInvariant

An AdamW with separate update kernels is not replay invariant. Under the default placement,
`InPlan`, `make` returns InvalidDescription naming "cannot be compiled into the step" and
`PerStep`.

## PerStepKeepsTheOptimizerOutOfThePlan

The same optimizer under `PerStep` is accepted. `optimizer_is_in_plan()` is false, `optimizer()`
is the optimizer passed, and two runs leave a run count of 2.

## TheDefaultStepHoldsTheOptimizerInThePlan

A fused SGD under the default options is recorded into the plan.

## TheDefaultStepHasNoHostStageAndNoLeadPart

The same step has no host stage and no lead part.

## OneRunOfTheDefaultStepCountsOnce

One run of the same step leaves a run count of 1.

## AnUpdateApartFromTheRunIsRefused

After one run of the default step, `update()` returns `InvalidDescription` with "No batch of this
training step waits for an update", `pending()` is 0 and the optimizer's step count stays at 1.

## AHostStageRunsTheHostWorkBetweenTheTwoParts

With a host stage that reads the logits the step has a lead part. `run` with host work calls the
work once; at that moment the lead part has run once and the rest has not run. After the call
the rest has run once.

## RestoringTheRunCountSetsEveryPart

On a fresh step with a host stage, `restore_run_count(5)` sets the run count of the lead part
and of the rest to 5.

## BeforeUpdateRecordsAheadOfTheOptimizerAndAfterUpdateBehindIt

With a probe as `before_update` and another as `after_update`, each records once. The first sees
the optimizer not yet recorded and the second sees it recorded.

## BothRecordersFollowEveryReplay

Two runs call each probe's two replay hooks twice.

## AfterUpdateIsRefusedBesideAPerStepOptimizer

`after_update` beside `PerStep` would run before the optimizer, so `make` returns
InvalidDescription naming `after_update` and `InPlan`, and the probe never records.

## DeferredLeavesTheUpdateToTheOwnerOfTheStep

A step made with `OptimizerPlacement::Deferred` runs once. `optimizer_is_in_plan()` is false,
the optimizer is in no compiled step, and its `step_count()` is 0: the step neither records nor
steps the update.

## AfterUpdateIsRefusedBesideADeferredOptimizer

`after_update` beside `OptimizerPlacement::Deferred` returns `InvalidDescription` with
"after_update" and "Deferred", and the probe records nothing.
