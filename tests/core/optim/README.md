# tests/core/optim

The tests of the module `core/optim`, one file per header of `modules/core/optim/include/`. The suite prefix of a case gives its ctest label. A test file with no section below has a page of its own beside it, `<file>.md`.

## test_apply_step_schedule.cpp

Suites: `Small_ApplyStepSchedule`, `Small_ApplyStepScheduleUpdates`, `Small_LearningRateCheck`,
`Small_LearningRateAccepted`.

Tests `Optim::apply_step_schedule` and `Optim::check_learning_rate`. The fixture runs on a
`HostExecutionBackend` and gives each optimizer one float32 parameter of three zeros whose
gradient is 2 in every element. The schedule most cases use has the base rate 0.5 and halves at
updates 2 and 3. Every rate and every parameter value is a power of two or a sum of them, so the
comparisons are exact; only the midpoint of a cosine decay rounds, and it goes through a derived
tolerance.

### TheRateSetIsTheScheduleAtTheNextUpdate

Over an SGD made with the rate 0.75, four calls of `apply_step_schedule`, each followed by a
step, return 0.5, 0.25, 0.125 and 0.125. `learning_rate()` equals the returned rate after each
call, and `step_count()` ends at 4.

### AnUpdateUsesTheRateThatWasSet

One row per number of updates: after one, two and three updates every element of the parameter
is -1, -1.5 and -1.75, the running sum of minus the applied rate times the gradient.

### AdamWTakesTheRateThroughTheSameSeam

After `apply_step_schedule` returns 0.5 over an AdamW made with the rate 0.75,
`options().learning_rate` is 0.5.

### ARateNoUpdateCanUseIsRefused, AZeroOrPositiveRateIsAccepted

`check_learning_rate` fails with `InvalidDescription`, "learning rate" and "negative or not
finite" for -0.1, minus infinity, infinity and NaN, and is ok for 0 and 0.5.
`Optimizer::set_learning_rate` stops the process on the same refusal.

### ACosineScheduleSetsTheWarmupRate

A `CosineSchedule` with the base rate 0.5, two warm-up updates and four updates in total gives
0.25 before the first update.

### AHeldCosineScheduleSetsTheBaseRateAfterTheWarmup

Held behind `RateSchedule` by `make_rate_schedule`, the same schedule gives 0.5 before the
second update, and `learning_rate()` is 0.5.

### AHeldStepScheduleSetsTheRateOfTheThirdUpdate

The halving schedule held behind `RateSchedule` gives 0.125 before the third update.

### ACosineScheduleSetsHalfTheBaseRateAtTheMidpointOfTheDecay

The cosine schedule gives 0.25 before the third update, within the derived double tolerance.

## test_cosine_schedule.cpp

Suites: `Small_CosineSchedule`, `Medium_CosineScheduleFatal`.

Tests `Optim::CosineSchedule::rate_at`, `Optim::validate_cosine_schedule` and the section
reader and writer of `cosine_schedule_section.hpp`. The schedule most cases start from has the
base rate 1, 10 warm-up updates, 110 updates in total and the final rate 0.1. Rates are compared
within 1e-15.

### TheWarmupIsLinear

The rate at iterations 0, 1, 5 and 10 is 0, 0.1, 0.5 and 1.

### TheDecayFollowsHalfACosine

At iterations 35, 60 and 85 the rate is 0.1 + 0.9 * 0.5 * (1 + c), where c is the square root
of 2 over 2, then 0, then minus the square root of 2 over 2. The middle value is 0.55.

### TheRateStaysAtTheFinalOne

The rate at iterations 110 and 1000000 is 0.1.

### WithoutAWarmupTheFirstRateIsTheBaseRate

With `warmup_iterations` 0 the rate at iteration 0 is 1 and the rate at iteration 1 is below 1.

### ADecayOfNoLengthDividesByNothing

With `total_iterations` equal to `warmup_iterations`, `validate_cosine_schedule` is ok, the rate
at iteration 9 is 0.9 and the rate at iteration 10 is 0.1.

### ANegativeIterationIsFatal

Size (RW-166): the death check runs in a child process and took more than the 0.1 s of a
`small` test on the debug build, so the case is in `Medium_CosineScheduleFatal`; a death test is `medium` by its
size rule.

`rate_at(-1)` stops the process with a report containing "iteration 0 or later".

### TheCheckRefusesWhatRateAtCannotUse

`validate_cosine_schedule` fails with `InvalidDescription` for a warm-up of -1 ("warm-up",
"negative"), a total of 5 under a warm-up of 10 ("ends at iteration 5", "warm-up of 10"), a
final rate of -0.1 ("final rate", "negative") and a final rate of 2 ("above the base rate").

### ASectionRoundTripsEveryField

A schedule with the base rate 0.0006 and the final rate 0.00006 goes through
`write_cosine_schedule_section`, `Config::write_json`, `parse_json` and
`read_cosine_schedule_section`. The section's `type` is "cosine" and the four fields read back
equal to the ones written.

### AnEmptySectionReadsAsTheDefaults

`read_cosine_schedule_section` over `{}` returns a base rate of 0, a warm-up of 0, a total of 0
and a final rate of 0.

### TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `step` ("schedule 'type'", "'step'",
"the cosine schedule states 'cosine'"), the key `steps` ("schedule does not accept 'steps'",
"'total_iterations'"), a `total_iterations` of 1.5 ("schedule 'total_iterations'", "whole
number"), a final rate above the base rate ("schedule: ", "above the base rate") and an array
in place of the section ("schedule must be an object").

### TheWriterRefusesARateThatIsNotFinite

`write_cosine_schedule_section` over a base rate of infinity fails with `InvalidDescription`
and a message containing "schedule 'base_rate'" and "finite".

## test_rate_schedule.cpp

Suites: `Small_RateSchedule`.

Tests `Optim::RateSchedule`, the interface a run holds its schedule through: the section reader
and writer of `rate_schedule_section.hpp`, `rate_at`, `base_rate`, `type_name`, `describe`,
`make_rate_schedule` and `Optim::read_rate_schedule`. The step section has the base rate 0.5 and
one step at 3 of scale 0.5. The cosine section has the base rate 0.25, a warm-up of 2, a total
of 10 and the final rate 0.125. A rate is compared with a tolerance of 0.

### ASectionIsReadByTheTypeItStates

The step section reads as a schedule whose `type_name()` is "step", and the cosine section as
one whose `type_name()` is "cosine".

### ASectionWithoutATypeIsAStepSchedule

`{"base_rate": 0.5}` reads as a schedule whose `type_name()` is "step".

### AnUnknownTypeIsRefusedWithTheTypesThereAre

The type `staircase` fails with `InvalidDescription`, "schedule 'type' is 'staircase'" and each
of the seven types in quotes. A `type` of 3 fails with "schedule 'type' must be a string", and
the number 7 in place of the section with "schedule must be an object".

### AKeyOfAnotherTypeIsRefused

`steps` in a cosine section fails with "does not accept 'steps'", and `final_rate` in a step
section with "does not accept 'final_rate'".

### TheRateIsThatOfTheCurveRead

`rate_at` of the step schedule is 0.5 at iteration 2 and 0.25 at iteration 3. `rate_at` of the
cosine schedule is 0.125 at iterations 1 and 10. `base_rate()` is 0.5 and 0.25.

### AWrittenSectionStatesItsTypeAndReadsBack

`write_rate_schedule_section` of the cosine schedule gives a section whose `type` is "cosine".
It reads back as a schedule of the type "cosine" with the base rate 0.25 and the rate 0.125 at
iteration 1.

### ARunReadsACosineSection

`read_rate_schedule` returns a schedule of the type "cosine" for the cosine section beside
`{}`. The null section, the rate stated twice and the missing base rate are the cases of
`test_run_schedule.cpp`.

### ACurveIsCheckedByItsOwnValidationBeforeItIsHeld

`make_rate_schedule` fails with `InvalidDescription`, "2 steps" and "1 scales" for a
`StepSchedule` of two steps and one scale. It returns a schedule of the type "cosine" for a
`CosineSchedule` with the base rate 0.5 and a total of 10.

### AScheduleDescribesItselfAsItsCurveDoes

A `StepSchedule` with the base rate 0.5, a warm-up of 3 and one step, held by
`make_rate_schedule`, describes itself as "scheduled from 0.5, 3 warm-up iterations, 1 steps",
the text `StepSchedule::describe` returns.

## test_run_schedule.cpp

Suites: `Small_RunSchedule`.

Tests `Optim::read_rate_schedule`, which takes the schedule section and the optimizer section
of a training file. The schedule section of the cases is a step schedule with the base rate
0.00261, a warm-up of 1000 and one step at 400000 of scale 0.1.

### ANullSectionYieldsNoSchedule

A null schedule section beside an optimizer that states `learning_rate` returns a null pointer.

### AScheduleIsReadWhenTheOptimizerStatesNoRate

The schedule section beside `{"momentum": 0.9}` returns a schedule of the type "step" with the
base rate 0.00261. Its rate is 0.00261 / 16 at iteration 500, half the warm-up at the default
power of 4, then 0.00261 at iteration 399999 and 0.000261 at iteration 400000.

### ARateStatedTwiceIsRefused

The schedule section beside `{"learning_rate": 0.00261}` fails with `InvalidDescription` and a
message containing "stated twice", `'learning_rate'` and `'base_rate'`.

### AScheduleWithoutABaseRateIsRefused

`{"type": "step"}` fails with `InvalidDescription`, `'base_rate'` and "above zero".

### ABaseRateNotAboveZeroIsRefused

The base rates 0 and -0.01 each fail with `InvalidDescription`, `'base_rate'` and "above zero".

### WhatTheSectionReaderRefusesIsRefused

A section with the key `gamma` fails with `InvalidDescription`, "schedule" and `'gamma'`. A
string in place of the section fails with "schedule" and "object".

## test_run_state.cpp

Suites: `Small_OptimizerRunState`, `Small_SGDStateNames`, `Small_StateOwner`, `Small_ScalarList`,
`Small_ScalarListFit`, `Small_LossScaleStateRestore`, `Small_LossScaleStateRefusal`.

Tests `Optimizer::run_state`, `restore_scalars`, `append_run_state`, `restore_run_scalars`,
`Optim::check_state_owner`,
`Optim::check_scalar_list`, `Optim::sgd_state_names` and `Optim::LossScaleState::restore`. The
`Small_OptimizerRunState` fixture runs on a `HostExecutionBackend` and makes the slots `weight`
and `bias`, each three float32 zeros with a gradient of ones.

### SGDListsOneMomentumBufferPerSlot

An SGD with momentum 0.9 has `type_name()` "sgd" and its run state lists the tensors
`weight.momentum` and `bias.momentum`, the first of three elements.

### SGDListsItsStepCount

After one step the run state's one scalar is `step_count`, a `uint64_t` of 1.

### NoMomentumNamesNoTensor

`sgd_state_names` of two slot names with momentum 0 lists no name.

### AdamWListsBothMomentsOfEachSlot

`type_name()` is "adamw" and the run state lists `weight.first_moment`, `weight.second_moment`,
`bias.first_moment` and `bias.second_moment`, in that order.

### AListedTensorSharesTheOptimizersStorage

The first listed tensor has the data pointer of `first_moment(0)` and the fourth that of
`second_moment(1)`.

### TheStepCountIsRestored, TheNextUpdateCountsOnFromTheRestoredCount

After `restore_scalars` with a step count of 41, `step_count()` is 41; after one more step it is
42.

### TheOwnTypeIsAccepted, AnotherTypeIsRefusedWithBothNames

`check_state_owner("sgd", "sgd")` is ok; `check_state_owner("adamw", "sgd")` fails with
`Incompatible`, `'adamw'` and `'sgd'`.

### AScalarThatDoesNotFitIsRefusedByName, TheListTheOptimizerKeepsIsAccepted

`check_scalar_list` against the one scalar `step_count` fails with `Incompatible` for no scalar
("does not hold", "'step_count'"), for an added `loss_scale` ("'loss_scale'", "does not keep"),
for `step_count` given twice ("more than once") and for a `step_count` that is a real ("a real
number where a count is kept"); it is ok for the one `step_count` as a count.

### ARefusedScalarListLeavesTheStepCount

`restore_scalars` with a mistyped `step_count` fails with `Incompatible` and the step count stays
0.

### TakesASavedScale, TheRestoredCountContinuesTheGrowthInterval

`restore(4096.0, 1999)` is ok and sets the scale to 4096 and the count of good steps to 1999.
One `observe(false)` then gives the scale 8192 and the count 0.

### RestoreRefusesWhatTheStateCannotHold, ARefusedRestoreLeavesTheScale

`restore` fails with `Incompatible` for the scale 3000 ("power of two"), the scale 0.5
("bounds") and a count of 2000 ("growth interval"), and a refused restore leaves the scale where
it was.

### AnOptimizerAppendsItsListingBehindWhatIsHeld

A run state that already holds the scalar `other.count` takes the listing of an SGD with momentum
through `append_run_state`: `other.count` stays first, `step_count` follows it, and the two
momentum buffers are listed.

### AnOptimizerRestoresFromAListingOfAWholeRun

`restore_run_scalars` over `step_count` of 41 and a scalar `other.count` succeeds, and the step
count is 41: a scalar of another keeper is left alone.

### AListingWithoutTheStepCountIsRefused

`restore_run_scalars` over `other.count` alone returns `Incompatible` naming `'step_count'` and
the type `'sgd'`.

## test_step_schedule.cpp

Suites: `Small_StepSchedule`.

Tests `Optim::StepSchedule::rate_at` and `Optim::validate_step_schedule`. Every case starts from
the base rate 0.001, and the warm-up cases use 1000 warm-up updates at the default power 4. A
rate is compared with a value the test computes in double, within 1e-15 plus 1e-12 times the
expected value.

### ConstantPolicyKeepsBaseRate

With no warm-up and no step, the rate at iterations 0, 1 and 1000000 is the base rate.

### WarmupRisesAsPowerOfIterationFraction

During the warm-up the rate is the base rate times (iteration / 1000) to the power 4. The case
checks iterations 0, 1, 500 and 999, and the rate at 0 is 0.

### WarmupEndsAtItsLengthWithTheBaseRate

At iterations 1000 and 1001 the rate is the base rate.

### WarmupPowerIsTheExponentOfTheRamp

With `warmup_power` 1 the rate at iteration 250 is a quarter of the base rate. With
`warmup_power` 2 the rate at iteration 500 is a quarter of the base rate.

### StepAppliesAtItsListedIteration

With steps at 400 and 450, each of scale 0.1, the rate is the base rate at 399, a tenth of it
from 400 to 449 and a hundredth of it at 450 and 451.

### WarmupReplacesThePolicyUntilItsLength

With a step at 500 of scale 0.1 inside the warm-up, the rates at 500 and 999 are the plain
warm-up values. At 1000 the rate is a tenth of the base rate.

### StepAtFirstIterationPastWarmupApplies

With a step at 1000 of scale 0.5, the rate at 999 is the warm-up value and the rate at 1000 is
half the base rate.

### ValidateAcceptsAnEmptySchedule, ValidateAcceptsAscendingSteps

`validate_step_schedule` is ok for a default `StepSchedule` and for a warm-up schedule with
steps at 400 and 450 and two scales.

### ValidateRefusesABadStepList

One row per list: steps 450 then 400 and steps 400 and 400 fail with "strictly ascend"; one step
with two scales fails with "1 steps and 2 scales"; two steps with one scale fail with "2 steps
and 1 scales". Each is `InvalidDescription`.

### ValidateRefusesANegativeWarmupValue

One row per value: a `warmup_iterations` of -1 fails with "warm-up of -1 iterations" and a
`warmup_power` of -1 with "warm-up power of -1". Each is `InvalidDescription`.

## test_step_schedule_section.cpp

Suites: `Small_StepScheduleSection`.

Tests `Optim::read_step_schedule_section` and `Optim::write_step_schedule_section`. The full
section states `type`, `base_rate`, `warmup_iterations`, `warmup_power`, `steps` and `scales`.
A round trip writes a schedule to a section, the section to JSON text, parses the text and
reads it, and compares every field exactly.

### AScheduleRoundTripsThroughItsSection

One row per schedule: a default `StepSchedule`, and one with the base rate 0.00261, a warm-up of
1000 at the power 2.5, steps at 400000 and 450000 and the scales 0.1 and 0.3.

### AFullSectionRoundTripsThroughItsSchedule

The full section, read to a schedule and written back, gives the same JSON text as the section
itself.

### ReadsEveryFieldOfASection

The full section reads as the base rate 0.00261, a warm-up of 1000, the power 4, the steps
400000 and 450000 and the scales 0.1 and 0.1.

### AKeyLeftOutKeepsTheDefaultOfItsField

`{}` and `{"type": "step"}` each read as a default `StepSchedule`. `{"base_rate": 0.01}` reads
as a default schedule whose base rate is 0.01.

### WritesTheTypeAndEveryKeyInOrder

The written section has the keys `type`, `base_rate`, `warmup_iterations`, `warmup_power`,
`steps`, `scales`, in that order. `type` is `K_STEP_SCHEDULE_TYPE`, `warmup_iterations` is 1000
and the second step is 450000.

### ReadsAWholeNumberAsTheBaseRate, ReadsAWholeNumberAsTheWarmupPower, ReadsAWholeNumberAsAScale

A section with `base_rate` 1 reads as 1.0, one with `warmup_power` 2 as 2.0, and one with the
step 10 and the scale 3 as the scale 3.0.

### RefusesASectionThatIsNotAnObject

An array and a null value each fail with `InvalidDescription`, "schedule" and "an object".

### RefusesAnotherType

The type `cosine` fails with "schedule 'type'", `'cosine'` and `'step'`. A `type` of 1 fails
with "schedule 'type'" and "a string".

### RefusesAnUnknownKey

The key `burn_in` fails with `InvalidDescription` and a message containing "schedule",
`'burn_in'`, "'type', 'base_rate'" and `'scales'`.

### RefusesAValueOfAnotherKind

Five sections fail with `InvalidDescription`: a string `base_rate` ("schedule 'base_rate'", "a
number"), a `warmup_iterations` of 1.5 ("a whole number"), a `steps` of 100 ("an array"), a
step of 20.5 ("schedule 'steps' entry 1", "a whole number") and a scale of "half" ("schedule
'scales' entry 0", "a number").

### RefusesTheSchedulesTheScheduleCheckRefuses

The reader fails with `InvalidDescription` and "schedule" for two steps without scales ("2
steps", "0 scales"), for steps 200 then 100 ("strictly ascend"), for a warm-up of -1 ("-1",
"negative") and for a warm-up power of -2 ("-2", "negative").

### WriterRefusesANumberThatIsNotFinite

The writer fails with `InvalidDescription` and "finite" for an infinite base rate ("schedule
'base_rate'"), an infinite warm-up power ("schedule 'warmup_power'") and a NaN second scale
("schedule 'scales' entry 1").

### WriterRefusesTheSchedulesTheScheduleCheckRefuses

The writer fails with `InvalidDescription` and "schedule" for two steps with one scale ("2
steps", "1 scales") and for steps 450000 then 400000 ("strictly ascend").

## test_loss_scaler.cpp

Suites: `Small_LossScaling`.

Tests the dynamic loss-scaling rule on LossScaleState, with no device involved.

This file tests the dynamic-scaling rule with no device in the measurement.

LossScaleState is split out of LossScaler so that this file can exist. "The scale doubles after
exactly N clean steps" is a property of the rule, not of a kernel. Asserting it through a
training run would make every one of these cases cost a compile and a replay while proving less.

The control matters as much as the case. A growth test that only ran N clean steps and saw a
doubling would pass against an implementation that doubled after every step, so each growth
assertion in this file is paired with the N-1 run that must not double.

### TheScaleStartsWhereItWasAsked

A state made with the initial scale 65536 reports that scale, its inverse 1 / 65536, no
skipped last step and 0 skipped steps.

### AnOverflowHalvesTheScaleAndSkipsTheStep

From the initial scale 1024, `observe(true)` gives the scale 512. The last step counts as
skipped, and the state reports 1 skipped step, 1 backoff and 0 growths.

### TheScaleDoublesAfterExactlyTheGrowthInterval

From the initial scale 1024 with a growth interval of 4, four clean steps give the scale
2048, 1 growth and no skipped last step.

### OneStepShortOfTheIntervalTheScaleDoesNotMove

This case is the control for TheScaleDoublesAfterExactlyTheGrowthInterval. Without it, "the
scale doubled after four clean steps" is equally true of an implementation that doubles after
one.

### AnOverflowRestartsTheRunOfCleanSteps

Three clean steps since the overflow is one short of the interval, so nothing has grown back.
The scale is still the backed-off one.

### GrowthStopsAtTheCeilingWithoutCountingAGrowth

With an interval of 1, the initial scale 1024 and the maximum 2048, one clean step gives 2048.
A second leaves the scale at 2048 and the growth count at 1.

### BackoffStopsAtTheFloorButStillSkipsTheStep

At the floor the scale cannot go lower. The step is still garbage and must still be thrown
away, or an overflowed gradient reaches the weights the moment the backoff bottoms out.

### ANonDyadicConstantIsRefusedByName

Every constant is a power of two so that scaling and unscaling change only the exponent field.
A scale of 3 would work and would quietly make every gradient in the model carry a rounding
error, so it is refused.

### AnInitialScaleOutsideTheBoundsIsRefused, AZeroGrowthIntervalIsRefused

`LossScaleState::make` fails with `InvalidDescription` for an initial scale of 65536 above a
maximum of 1024 ("outside the bounds") and for a growth interval of 0
("growth interval must be positive").

### EveryReachableScaleHasAnExactReciprocal

The loss-scaling design is arranged around this property, and the test asserts it on the rule
itself. Over 40 steps with an overflow on every fifth, the product of the scale and its inverse
is 1 after each step, so the reciprocal is exact and the round trip is lossless.

### On constructing the overflow

This workload does not overflow on its own. Measured on this machine, fp16 without loss scaling
neither stalls nor diverges on it: both arms converge to the same loss. There is no natural
overflow to wait for, and a test that ran the demo with scaling on would prove nothing, since the
demo converged without scaling too. The tests therefore build the overflow. The run starts at a
scale of 2^20, which puts the fp32 logit gradient just past binary16's largest finite value of
65504. The cast into the backward matmul then produces infinities, which are real overflow and not
a simulation of it.

### K_OVERFLOWING_SCALE

The logit gradient is about 1/K_BATCH, so a scale of 2^20 puts it at roughly 65536 in fp32, just past
binary16's largest finite 65504. The backward matmul that sums over the batch takes it further. The
scale was chosen to be recoverable as well as overflowing. The run in
AnFP16OverflowIsDetectedAndBacksTheScaleOff has to reach a clean scale within its step budget,
because "the backoff never helped" and "the backoff was never given enough steps" are the same
observation and only one of them is a defect.

### train_scaled

The helper sets the scaler on the optimizer before it constructs the trainer, which records the
update into the plan. The screens have to be recorded ahead of the updates, and the optimizer owns
that ordering only once it knows about the scaler.

### AnFP16OverflowIsDetectedAndBacksTheScaleOff

This is the end-to-end case. A scale chosen to overflow binary16 produces infinities in the fp32
gradient buffers, count_nonfinite sees them, and the state machine backs the scale off until the
overflow stops.

The test then asserts that the run recovers. The backed-off scale has to reach the device, or every
step overflows for ever and the loop learns nothing while reporting a healthy loss. This assertion
pins the scale as a value the host rewrites between replays and not as a constant: a scaler whose
before_replay() did nothing would still back off on the host and would fail here.

The test asserts that the step counter does not advance through a thrown-away step. SGD's
first-step flag and AdamW's bias corrections are both derived from the counter.

The last assertion is that the final loss is finite. A loop that went NaN would report NaN there,
and no comparison against a threshold would catch a NaN.

### TheSameScaleInFloat32OverflowsNothing

This test is the control for AnFP16OverflowIsDetectedAndBacksTheScaleOff. Without it, "steps were
skipped" says nothing about fp16: an implementation that skipped every step would pass that test.
The same scale under the fp32 policy is nowhere near float32's range, so nothing may overflow and
nothing may be thrown away.

### ASkippedStepLeavesTheParametersAndMomentsBitIdentical

The gate exists for this assertion. A skip spelled through the existing scalars (step size zero,
beta1 one) looks like an identity and is not one: `m = 1*m + 0*inf` is NaN, and the optimizer never
recovers. So the test reads the moments as raw bytes before and after, and not only the parameters.

The test takes one healthy step first. The moments are then non-zero, and a NaN written into them
can be told apart from the zero they started at.

The poisoned gradient is non-finite, which is what an overflowed fp16 backward pass hands the
optimizer.

The test also asserts that the step counter did not move, so the next step's bias corrections are
the ones the skipped step would have used.

### ACleanStepUnderTheSameScalerStillMovesEverything

This test is the control for ASkippedStepLeavesTheParametersAndMomentsBitIdentical. With a finite
gradient the same machinery must move what the skipped step left alone, and the test asserts that
the parameter, the first moment and the step counter all changed. Otherwise an optimizer that had
stopped working altogether would satisfy "nothing changed".

### UnscalingByAPowerOfTwoIsExact

Scaling by a power of two changes only the exponent field, so the round trip is lossless and the
comparison is EXPECT_EQ. A tolerance would hide the defects this test exists to catch: a scale that
is not dyadic, or an unscale folded in after the moments when it belongs before them.

### TheStepIsCompiledOnceThoughTheScaleChanges

This test is the reason the scale is a device-resident value and not an Attributes slot. An
attribute is a compile-time constant baked into the recorded task, so every backoff and every
growth would recompile the step, and the loop would converge the same way while paying graph
analysis on each of them. The test's run is arranged so that the scale changes during it.

### ABackingOffScaleStillCompilesOnce

This test is the overflowing arm of the same guarantee. Backoffs are the direction that happens
under load, and they must not recompile either.

### TheSeparateUpdateKernelRefusesAScaler

The separate spelling has no branch to take, so it would unscale correctly and then apply every
overflowed step anyway. The optimizer refuses the combination by name and does not downgrade it
silently.
