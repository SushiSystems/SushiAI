# tests/core/optim/test_cosine_restarts_schedule.cpp


Suites: `Small_CosineRestartsSchedule`, `Medium_CosineRestartsScheduleFatal`.

Tests `Optim::CosineRestartsSchedule::rate_at` and `describe`, and
`Optim::validate_cosine_restarts_schedule`.

This file needs no device. The schedule most cases start from has the base rate 1, 10 warm-up
updates, a first cycle of 40 updates and the final rate 0.2; a case states the multiplier it
uses. Rates are compared within 16 unit roundoffs of double.

## TheWarmupIsLinear

The rate at iterations 0, 5 and 9 is 0, 0.5 and 0.9.

## ACycleFollowsHalfACosine

With a multiplier of 1 the rate is 1 at iteration 10, 0.2 + 0.8 * 0.5 * (1 + c) at iteration
20, where c is the square root of 2 over 2, and 0.6 at iteration 30.

## CyclesOfOneLengthRestartAtTheBaseRate

With a multiplier of 1 the rate is 1 at iterations 50 and 90, where a cycle starts, and 0.6 at
iterations 70 and 4000030, the middle of a cycle.

## AMultiplierOfTwoDoublesEachCycle

With a multiplier of 2 the cycles start at iterations 10, 50 and 130 and last 40, 80 and 160
updates. The rate is 1 at iterations 50 and 130, 0.2 + 0.8 * 0.5 * (1 + c) at iteration 70, a
quarter of the second cycle, and 0.6 at iterations 90 and 210, the middles of the second and
the third.

## ACycleEndsJustAboveTheFinalRate

At iteration 49, the last update of the first cycle, the rate is above 0.2 and below 0.21.

## WithoutAWarmupTheFirstRateIsTheBaseRate

With `warmup_iterations` 0 the rate is 1 at iteration 0 and 0.6 at iteration 20.

## TheLineNamesTheCycleAndItsMultiplier

With the base rate 0.5, the final rate 0.25 and a multiplier of 2, `describe()` returns
"scheduled from 0.5, 10 warm-up iterations, cosine to 0.25 in cycles of 40 iterations times 2".

## ANegativeIterationIsFatal

`rate_at(-1)` stops the process with a report containing "iteration 0 or later". The death
check runs in a child process, so the case is in `Medium_CosineRestartsScheduleFatal`.

## TheCheckRefusesWhatRateAtCannotUse

`validate_cosine_restarts_schedule` fails with `InvalidDescription` for a warm-up of -1
("warm-up", "negative"), a first cycle of 0 ("first cycle of 0 iterations", "at least one"), a
multiplier of 0 ("cycle multiplier of 0", "below 1"), a final rate of -0.1 ("final rate",
"negative") and a final rate of 2 ("above the base rate", "cosine_restarts schedule").
