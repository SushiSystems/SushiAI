# tests/layers/train/test_freeze_phases.cpp


Suites: `Small_FreezePhases`.

Tests `plan_freeze_phases`, `freeze_stage_at` and `add_thaw_warmup` of `freeze_phases.hpp`.
Every case works on names and numbers and needs no engine.

## rules

`stem.*` thaws at epoch 2 with a warmup of 8 updates, `head.bias` thaws at epoch 4 without one,
and `body.*` never thaws.

## The phases

A run of 5 epochs from epoch 1 is cut at 2 and at 4. A run from epoch 4 lies past every thaw and
is one phase. Two epochs share a stage exactly when no rule thaws between them, which the run
loop uses to decide whether to rebuild the step.

## AThawedSlotMovesToAGroupThatWarmsUpFromItsThaw

With 10 updates an epoch, the thaw of `stem.*` at epoch 2 lies at update 20. Both `stem` slots
move to one copy of the stated group, which keeps its rate scale of 0.5 and warms up over 8
updates from update 20. `head.bias` thawed without a warmup and `head.weight` was never frozen,
so both stay in group 0.

## AThawedGroupRampsOnlyItsRateFromZero

The group of a thawed slot states a start rate of 0.1 and a start momentum of 0.8 for the run's
own warmup; its warmed copy starts at a rate of 0 and ramps no momentum, since the optimizer it
joins is already running.
