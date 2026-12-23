# tests/applications/programs/source/test_run_preparation.cpp

Suite: `Medium_RunPreparation`, in `sushiai_programs_tests`.

Tests `prepare_run` of `run_preparation.hpp` over the `tiny_yolo` training file and, for the
precision of a file, over the tiny run's training file at version 7: `rings` in two batches of 8,
`adamw`, two epochs.

## PreparedTinyRun, prepare_tiny

A `PreparedTinyRun` holds the tiny run's training file, its model file and the `RunBuild` over
them. `prepare_tiny` runs `prepare_run` over that file with the given members after its epochs.

## AFileWithNoWeightsStartsAtItsSeedBeforeTheFirstBatch

A file that states neither `weights` nor `resume` builds a `PreparedRun` that starts at the seed of
the file, 7, at batch 0, with the optimizer at step 0.

## AnFp16FileAttachesALossScalerAtItsScale

A file whose fp16 `precision` states an initial loss scale of 1024 builds an optimizer with a loss
scaler at the scale 1024 and a `PreparedRun` that names a precision policy.

## AFileWithoutPrecisionAttachesNoLossScaler

A file that states no `precision` builds an optimizer with no loss scaler and a `PreparedRun`
with no precision policy.

## AnFp16RunResumesAtTheStepCountOfItsCheckpoint

An fp16 run writes its checkpoint through `run_training_file`, and a second file with the same
`precision` resumes from it. The optimizer of the resumed build stands at the step count the first
run reported, so the saved loss scale found a scaler to be restored into.

## AFileWithoutParameterGroupsSortsItsSlotsByRole

The optimizer of a tiny run without `parameter_groups` holds two groups, and only the first
decays.

## TheParameterGroupsOfAFileReachTheOptimizer

With the rules `*.bias` at the scale 2 and `*` at the scale 0.25, the run is prepared, which a rule
that takes no parameter would refuse, and the optimizer holds three groups with those two scales
behind the unmatched one.

## ARuleOverEveryNameTakesEverySlot

With the one rule `*`, `group_ids_of`, which reads the `group_id` of each slot of the optimizer,
returns 1 for every slot.

## ARuleThatTakesNoParameterRefusesTheRun

A rule over `no_such_layer.*` makes `prepare_run` return `InvalidDescription` naming the pattern
and "takes no parameter".

## AScheduleFreeRunHandsItsAverageOut

The tiny run's file with the optimizer replaced by `schedule_free_adamw` hands out the optimizer's
own average for evaluation, describes it as "schedule-free" and records nothing behind the update.

## AScheduleFreeRunTakesAFileOfAveragedWeights

A file with `averaged_weights`, no `ema` and the optimizer replaced by `schedule_free_adamw` is
prepared and hands out an average to write there.

## AveragedWeightsWithoutAnAverageAreRefused

A file with `averaged_weights` and neither `ema` nor a schedule-free optimizer is refused with
`InvalidDescription`, naming the key and the schedule-free optimizer.

## TheAverageOfAFileIsRecordedBehindTheUpdate, TheAverageOfAFileIsAKeeperOfItsCheckpoints

`K_AVERAGE` adds `"ema": {"decay": 0.5, "warmup_tau": 0}` to the tiny run's file. The build then
hands out `averaged_weights()`, and `PreparedRun::after_update` and the one entry of
`PreparedRun::keepers` point into the same object: each pointer is compared through
`dynamic_cast<const void*>`, which yields the address of the whole object behind an interface.

## AFileWithoutAnAverageKeepsNone

A file without the key has a null `averaged_weights()`, the description "none", a null
`after_update` and no keeper.

## TheDescriptionOfAnAverageStatesItsDecayAndCadence

With `K_AVERAGE`, `average_description()` is "exponential, decay 0.5, every 1".

## TheAverageOfAFreshRunStartsAtItsInitialisedWeights

The keeper of the run lists its state through `append_run_state`. Its first tensor, whose name is
`ema.` followed by the name of a tensor of the state, holds the elements of that tensor, read
after `prepare_run` returns, and the tensor holds a value that is not zero. The average is made
before the initialisers run, so the equality shows that it restarted after them.

## AnAverageOfARefusedDecayRefusesTheRun

`"ema": {"decay": 2}` makes `prepare_run` return `InvalidDescription` that names `ema` and
`'decay'`.
