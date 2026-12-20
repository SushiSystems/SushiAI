# tests/core/optim/test_weight_ema.cpp


Suites: `Small_WeightEMA`, `Small_WeightEMAOptions`, `Small_WeightEMADescription`,
`Medium_WeightEMA`, `Medium_WeightEMAFatal`.

Tests `Optim::WeightEMA`, `ema_weight_at`, `check_ema_options` and `describe_ema` of
`weight_ema.hpp`. The small
cases run on the host alone. The medium cases run the kernel of `ema_kernels.cpp` on the engine of
the program; their values are ones a float32 holds exactly, so every comparison but the uniform
mean of three is exact.

## constant_decay, uniform_mean, make_tensor, changed

`constant_decay` returns options with a decay and no warm-up, so the share of every averaged
update is one minus the decay. `uniform_mean` returns options of a uniform mean that starts after a
count of updates. `make_tensor` allocates a float32 tensor and writes values into it. `changed`
returns the default options with one field changed.

## AveragedStep, ScaledStep, make_average, compile, compile_scaled

`compile` builds an average over one tensor and a `Graph::CompiledStep` over a graph of no node
whose trailing recorder is the average, so one `run()` is one followed update. `compile_scaled`
builds an SGD optimizer over one parameter of {1, 2} with a `LossScaler` attached, an average of
decay 0.75 made with that scaler, and a step whose trailing work is the optimizer and then the
average. `make_average` builds an average that no step records.

## AConstantDecayGivesTheLiveValueOneMinusTheDecay

A decay of 0.75 with no warm-up gives a share of 0.25 at the first update and at the 42nd.

## TheWarmUpScalesTheDecayByItsExponential, TheWarmUpCountsAveragedUpdates

With a decay of 0.9 and a `warmup_tau` of 2, the share at averaged update n is
1 - 0.9 * (1 - exp(-n / 2)): the test works it out for n of 1 and 4. With `update_every` 3 the
sixth followed update is the second averaged one, and its share is that of n = 2.

## AnUpdateBetweenTwoAveragedOnesHasNoShare

With `update_every` 3 the first, second and fourth updates have a share of 0 and the third 0.25.

## AUniformMeanSharesOneOverItsCountAfterItsStart

A uniform mean that starts after 2 updates gives the first two a share of 0, the third 1, the
fourth 1/2 and the sixth 1/4.

## TheDefaultOptionsAreAccepted

`check_ema_options` returns success for `EMAOptions()`.

## AreRefusedNamingTheField

One row per refused field: a decay of 0, of 1 and of NaN name `'decay'`; a negative and an
infinite warm-up name `'warmup_tau'`; an `update_every` of 0 names `'update_every'`. Each is
`InvalidDescription`.

## AShadowStartsAsItsTensor

An average made over a tensor of {1.5, -2, 4} lists one average named `weight` that holds the same
three values.

## AnUpdateMovesTheShadowByItsShare

The shadow is {1, 2}, the tensor is rewritten to {5, -2} and the share is 0.25. One run leaves the
shadow at {2, 1} and `followed()` at 1.

## AnUpdateThatIsNotAveragedLeavesTheShadow

With `update_every` 2 the first run leaves the shadow at {1, 2} and counts the update.

## AUniformMeanIsTheMeanOfTheUpdatesItAverages

The tensor holds 3, 6 and 12 at three runs of a uniform mean; the shadow ends at 7 within
1024 unit roundoffs of float32. The shadow started at 100, which the first run replaces.

## TheFirstValueOfAUniformMeanReplacesTheShadow

A shadow of 1e10 and a tensor of 1: a share of 1 writes exactly 1. The sum
`shadow + (tensor - shadow)` would round to 0 in float32.

## ACleanStepUnderAScalerMovesTheShadow

A gradient of zeros leaves the parameter at the {5, -2} written after the average was made. The
shadow moves from {1, 2} to {2, 1} and the update is counted.

## AStepTheScalerSkipsLeavesTheShadowAndTheCount

A gradient with a NaN makes the scaler skip the step. The shadow stays at {1, 2} although the
parameter holds {5, -2}, and `followed()` stays at 0.

## TheRunStateListsEveryShadowAndTheCount

After one run, `append_run_state` appends one tensor named `ema.weight` and one count named
`ema.updates` whose value is 1.

## AListedTensorSharesTheStorageOfItsShadow

Values written through the tensor `append_run_state` listed are read back from `averages()`, which
is how a checkpoint load restores a shadow.

## ARestoreTakesTheCountFromTheRunState

`restore_run_scalars` over a list that holds `step_count` 3 and `ema.updates` 7 sets `followed()`
to 7.

## ARestoreWithoutTheCountIsRefused, ARestoreOfARealCountIsRefused

A list without `ema.updates` is `Incompatible` and names the scalar. A list that holds it as a real
number is `Incompatible` with "real number".

## EnteringAnEvaluationSwapsTheTensorAndItsShadow, LeavingTheEvaluationPutsBothBack

With a shadow of {1, 2} and a tensor of {5, -2}, `enter_evaluation` leaves the tensor at {1, 2},
the shadow at {5, -2} and `is_exchanged()` true. `leave_evaluation` restores both and the flag.

## AnEvaluationEnteredTwiceIsRefused, AnEvaluationThatWasNotEnteredCannotBeLeft

A second `enter_evaluation` returns `InvalidDescription` with "already exchanged", and a
`leave_evaluation` with no entry before it returns `InvalidDescription` with "no evaluation was
entered".

## TheRunStateIsRefusedWhileExchanged, ARestartIsRefusedWhileExchanged

Both return `InvalidDescription` with "exchanged" between the entry and the exit of an
evaluation.

## ARestartCopiesTheTensorAndZeroesTheCount

After one run over a tensor of {5, -2}, `restart` leaves the shadow at {5, -2} and `followed()`
at 0.

## NoSlotIsRefused, ANameHeldTwiceIsRefused, ANameThatCollidesWithTheCountIsRefused, ATensorOfWholeNumbersIsRefused, OptionsTheCheckRefusesAreRefused

`make` returns `InvalidDescription` for no slot ("at least one tensor"), two slots called `weight`
("twice"), a slot called `updates`, whose record would be `ema.updates`, an int64 tensor
("float32 and float64") and a decay of 1.5 (`'decay'`).

## AReplayWhileExchangedIsFatal

`before_replay` inside an evaluation stops the process with "exchanged with their average".

## AnExponentialAverageIsDescribedByItsDecayAndCadence, AUniformMeanIsDescribedByItsStartAndCadence

`describe_ema` returns "exponential, decay 0.5, every 4" for a decay of 0.5 and a cadence of 4,
and "uniform, after update 12, every 2" for a uniform mean that starts after update 12 with a
cadence of 2.
