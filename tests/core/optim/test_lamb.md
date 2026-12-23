# tests/core/optim/test_lamb.cpp


Suites: `Small_Lamb`, `Small_LambOptions`.

Tests `Optim::Lamb` and `Optim::check_lamb_options` of `lamb.hpp` on the host backend, over a
slot "weight" at (3, 4) that decays and a slot "bias" at (0.5, -0.5) that does not. The reference
is LAMB written in double in the test file: AdamW's bias-corrected direction with the decay added,
scaled by the clamped weight norm over the direction norm, and a ratio of 1 for a slot that does
not decay. Values are compared within 256 unit roundoffs of float.

## AnOptionOutsideItsRangeIsRefused

`beta1` of 1, `beta2` of -0.1, `eps` of 0, a negative `weight_norm_floor` and a ceiling under the
floor each fail with `InvalidDescription` and the name of the option.

## FiveStepsEqualTheReference

Five steps at a rate of 0.1 with `beta2` 0.5 and a weight decay of 0.25 leave both slots where the
reference leaves them.

## TheStepIsAsLongAsTheRateTimesTheWeightNorm

The gradients 1 and -1 give a direction of norm 1.414 on weights of norm 5, so the step at a rate
of 0.01 is 0.05 over the square root of 2 along each element.

## ASlotThatDoesNotDecayKeepsARatioOfOne

The same step on "bias" moves each element by the rate alone.

## TheClampBoundsTheWeightNormOfTheRatio

A ceiling of 1 shortens the step to the rate over the square root of 2 and a floor of 10 lengthens
it to ten times that.

## AZeroDirectionMovesNothing

A step with zero gradients from zero moments leaves "weight" unchanged.

## AResumedRunIsBitIdentical

A run that stops after two steps, moves its parameters, moments and step count into a new
optimizer and takes three more ends on the same bits as five steps in one run.

## TheUpdateReplays

`is_replay_invariant()` is true.
