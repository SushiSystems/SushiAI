# tests/core/optim/test_lion.cpp


Suites: `Small_Lion`, `Small_LionOptions`.

Tests `Optim::Lion` and `Optim::check_lion_options` of `lion.hpp` on the host backend, over one
slot "weight" that starts at 1. Expected values are worked by hand from
`theta <- theta (1 - lr wd) - lr sign(beta1 m + (1 - beta1) g)` and
`m <- beta2 m + (1 - beta2) g`, and compared within 8 unit roundoffs of float.

## ACoefficientOutsideItsRangeIsRefused

`beta1` of 1 and of -0.1, and `beta2` of 1 and of -0.1, each fail with `InvalidDescription`, the
name of the coefficient and "[0, 1)".

## TheFirstStepIsTheRateAgainstTheSignOfTheGradient

At a rate of 0.01 the gradients 0.5, -2 and 0 leave 0.99, 1.01 and 1.

## TheMomentumDecidesTheSignAgainstASmallGradient

After a step with the gradient 1 the momentum is 0.01. A second step with the gradient -0.05
interpolates to 0.004, so the parameter falls again, to 0.98.

## TheMomentumKeepsOneMinusBeta2OfTheGradient

With `beta2 = 0.75`, one step with the gradients 2 and -4 leaves the run state tensor
`weight.momentum` at 0.5 and -1.

## TheDecayShrinksTheParameterBeforeTheStep

At a rate of 0.01 and a weight decay of 0.5, one step with the gradient 1 leaves 0.985.

## ASlotThatDoesNotDecayKeepsItsScale

The same step on a slot whose `decays` is false leaves 0.99.

## DecayAllDecaysASlotThatDoesNotDecay

The same step with `decay_all` leaves 0.985.

## TheUpdateReplays

`is_replay_invariant()` is true.

## AFloat64SlotStepsWithinRoundoffsOfDouble

At a rate of 0.1, one step of a float64 slot over the gradients 0.5 and -2 leaves 0.9 and 1.1 within 8
unit roundoffs of double.
