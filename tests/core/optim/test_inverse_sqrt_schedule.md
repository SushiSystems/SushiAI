# tests/core/optim/test_inverse_sqrt_schedule.cpp


Suites: `Small_InverseSqrtSchedule`, `Medium_InverseSqrtScheduleFatal`.

Tests `Optim::InverseSqrtSchedule::rate_at` and `describe`, and
`Optim::validate_inverse_sqrt_schedule`.

This file needs no device. The schedule most cases start from has the base rate 1, 100 warm-up
updates and the final rate 0.1. Rates that go through a product or a root are compared within
16 unit roundoffs of double.

## TheWarmupIsLinear

The rate at iterations 0, 50 and 100 is 0, 0.5 and 1.

## TheRateFallsByTheRootOfTheUpdateCount

The rate at iterations 400, 1600 and 6400 is 0.5, 0.25 and 0.125: four times the updates halve
it.

## TheRateStopsAtTheFinalOne

The rate at iterations 40000 and 100000000 is 0.1, where the fall alone gives 0.05 and 0.001.

## AFinalRateOfZeroNeverStopsTheFall

With a final rate of 0 the rate at iterations 40000 and 100000000 is 0.05 and 0.001.

## TheLineNamesTheWarmupAndTheFloor

With the base rate 0.5 and the final rate 0.25, `describe()` returns "scheduled from 0.5, 100
warm-up iterations, inverse square root down to 0.25".

## ANegativeIterationIsFatal

`rate_at(-1)` stops the process with a report containing "iteration 0 or later". The death
check runs in a child process, so the case is in `Medium_InverseSqrtScheduleFatal`.

## TheCheckRefusesWhatRateAtCannotUse

`validate_inverse_sqrt_schedule` fails with `InvalidDescription` for a warm-up of 0 ("warm-up
of 0 iterations", "at least one"), a warm-up of -1 ("warm-up of -1 iterations"), a final rate
of -0.1 ("final rate", "negative") and a final rate of 2 ("above the base rate",
"inverse_sqrt schedule").
