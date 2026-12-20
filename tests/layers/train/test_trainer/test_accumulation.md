# tests/layers/train/test_trainer/test_accumulation.cpp


Suites: `Medium_TrainerAccumulation`.

Tests the `Train::Trainer` whose `TrainerOptions::accumulation_steps` is above 1: `run_step`,
`apply_update`, `pending_batches` and `fit`. That the mean of the batches equals one larger batch
is pinned in `tests/layers/train/test_micro_batch_step.cpp`; this file pins when the trainer
applies an update.

## Medium_TrainerAccumulation, data_options

The fixture builds a Linear, ReLU, Linear classifier over batches of 8, an SGD of rate 0.1, a
`SyntheticClassification` of five batches from `data_options`, and a trainer with the
accumulation and the epochs `prepare` is given. `run_batch` runs the step of one batch of the
data.

## AStepLeavesItsUpdatePending

After one step of a trainer that reads two batches per update, `pending_batches()` is 1 and the
optimizer has taken no step.

## ApplyUpdateTakesOneStepOverThePendingBatches

After two steps, `apply_update()` leaves `pending_batches()` at 0 and the optimizer's
`step_count()` at 1.

## FitUpdatesAfterItsBatchesAndAtTheEndOfAnEpoch

`fit` over two epochs of five batches, two batches per update, runs ten steps and six updates:
two full ones and one over the fifth batch in each epoch. No batch is left pending.

## AFitThatAccumulatesCompilesOnce

The report of that fit holds a compile count of 1, and `optimizer_is_in_plan()` is false: the
plan of the graph holds no update.

## ATrainerThatUpdatesInEveryStepRefusesApplyUpdate

`apply_update()` on a trainer with `accumulation_steps` 1 returns `InvalidDescription` naming
"accumulation_steps", and no batch is pending.

## AnAccumulationOfNoBatchIsRefused

`Trainer::make` with `accumulation_steps` 0 returns `InvalidDescription` naming
"accumulation_steps" and "at least one batch".

## AnAccumulationBesideAPerStepOptimizerIsRefused

`Trainer::make` with `accumulation_steps` 2 and `OptimizerPlacement::PerStep` returns
`InvalidDescription` with "accumulation_steps of 2" and "OptimizerPlacement::InPlan".
