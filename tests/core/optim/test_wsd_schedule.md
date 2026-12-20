# tests/core/optim/test_wsd_schedule.cpp


Suites: `Small_WSDSchedule`, `Medium_WSDScheduleFatal`.

Tests `Optim::WSDSchedule::rate_at` and `describe`, `Optim::decay_shape_name` and
`Optim::validate_wsd_schedule`.

This file needs no device. The schedule most cases start from has the base rate 1, 10 warm-up
updates, 20 stable updates, a decay of 40 updates that starts at iteration 30, and the final
rate 0.2. Rates that go through a product are compared within 16 unit roundoffs of double.

## TheWarmupIsLinear

The rate at iterations 0, 5 and 9 is 0, 0.5 and 0.9.

## TheStableStretchHoldsTheBaseRate

The rate at iterations 10 and 29 is 1.

## TheDecayStartsFromTheBaseRate

The rate at iteration 30 is 1, and the rate at iteration 31 is below 1.

## ALinearDecayFallsInEqualSteps

With the linear shape the rate at iterations 40, 50 and 60 is 0.8, 0.6 and 0.4.

## ACosineDecayFollowsHalfACosine

With the cosine shape the rate at iterations 40, 50 and 60 is 0.2 + 0.8 * 0.5 * (1 + c), where
c is the square root of 2 over 2, then 0, then minus the square root of 2 over 2.

## ASqrtDecayFallsByTheRootOfItsProgress

With the square-root shape and a decay of 400 updates, the rate at iterations 55, 130 and 255
is 0.8, 0.6 and 0.4: the decay has run 1/16, 1/4 and 9/16 of its length, whose roots are 1/4,
1/2 and 3/4.

## TheRateStaysAtTheFinalOne

The rate at iterations 70 and 1000000 is 0.2.

## WithoutAWarmupOrAStableStretchTheDecayStartsAtOnce

With no warm-up and no stable stretch `validate_wsd_schedule` is ok, and the rate is 1 at
iteration 0, 0.6 at iteration 20 and 0.2 at iteration 40.

## EachShapeHasItsName

`decay_shape_name` returns "linear", "cosine" and "sqrt".

## TheLineNamesTheThreePhases

With the base rate 0.5, the final rate 0.25 and the cosine shape, `describe()` returns
"scheduled from 0.5, 10 warm-up iterations, 20 stable, cosine decay to 0.25 over 40".

## ANegativeIterationIsFatal

`rate_at(-1)` stops the process with a report containing "iteration 0 or later". The death
check runs in a child process, so the case is in `Medium_WSDScheduleFatal`.

## TheCheckRefusesWhatRateAtCannotUse

`validate_wsd_schedule` fails with `InvalidDescription` for a warm-up of -1 ("warm-up",
"negative"), a stable stretch of -1 ("stable stretch of -1", "negative"), a decay of 0 ("decay
of 0 iterations", "at least one"), a final rate of -0.1 ("final rate", "negative") and a final
rate of 2 ("above the base rate", "wsd schedule").
