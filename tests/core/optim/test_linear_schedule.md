# tests/core/optim/test_linear_schedule.cpp


Suites: `Small_LinearSchedule`, `Medium_LinearScheduleFatal`.

Tests `Optim::LinearSchedule::rate_at` and `describe`, and `Optim::validate_linear_schedule`.

This file needs no device. The schedule most cases start from has the base rate 1, 10 warm-up
updates, 110 updates in total and the final rate 0.1. Rates that go through a product are
compared within 16 unit roundoffs of double.

## TheWarmupIsLinear

The rate at iterations 0, 1, 5 and 10 is 0, 0.1, 0.5 and 1.

## TheDecayFallsInEqualSteps

The rate at iterations 35, 60 and 85, the quarters of the decay, is 0.775, 0.55 and 0.325.

## TheRateStaysAtTheFinalOne

The rate at iterations 110 and 1000000 is 0.1.

## WithoutAWarmupTheFirstRateIsTheBaseRate

With `warmup_iterations` 0 the rate at iteration 0 is 1 and the rate at iteration 1 is below 1.

## ADecayOfNoLengthDividesByNothing

With `total_iterations` equal to `warmup_iterations`, `validate_linear_schedule` is ok, the rate
at iteration 9 is 0.9 and the rate at iteration 10 is 0.1.

## TheLineNamesTheWarmupAndTheEnd

With the base rate 0.5 and the final rate 0.25, `describe()` returns "scheduled from 0.5, 10
warm-up iterations, linear to 0.25 at iteration 110".

## ANegativeIterationIsFatal

`rate_at(-1)` stops the process with a report containing "iteration 0 or later". The death
check runs in a child process, so the case is in `Medium_LinearScheduleFatal`.

## TheCheckRefusesWhatRateAtCannotUse

`validate_linear_schedule` fails with `InvalidDescription` for a warm-up of -1 ("warm-up",
"negative"), a total of 5 under a warm-up of 10 ("ends at iteration 5", "warm-up of 10"), a
final rate of -0.1 ("final rate", "negative") and a final rate of 2 ("above the base rate",
"linear schedule").
