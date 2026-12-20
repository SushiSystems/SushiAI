# tests/core/optim/test_one_cycle_schedule.cpp


Suites: `Small_OneCycleSchedule`, `Medium_OneCycleScheduleFatal`.

Tests `Optim::OneCycleSchedule::rate_at` and `describe`, and
`Optim::validate_one_cycle_schedule`.

This file needs no device. The schedule most cases start from has the base rate 1, 200 updates
in total, a `pct_start` of 0.25, a `div_factor` of 10 and a `final_div_factor` of 100: it rises
from 0.1 to 1 by iteration 50 and falls to 0.01 by iteration 200. Rates that go through a
product are compared within 16 unit roundoffs of double.

## TheCycleStartsAtTheBaseRateOverTheDivFactor

The rate at iteration 0 is 0.1.

## TheRiseFollowsHalfACosine

With 240 updates in total the peak is at iteration 60. The rate is 0.325 at iteration 20, a
third of the rise, where the cosine of pi over 3 is one half; 0.55 at iteration 30; and 1 at
iteration 60.

## TheFallFollowsHalfACosine

The fall runs over the 150 updates from iteration 50. The rate is 0.01 + 0.99 * 0.75 at
iteration 100, a third of the fall, and 0.505 at iteration 125, its middle.

## TheRateStaysAtTheFinalOne

The rate at iterations 200 and 1000000 is 0.01.

## TheDefaultsAreThreeTenthsTwentyFiveAndTenThousand

A schedule built with no argument has a `pct_start` of 0.3, a `div_factor` of 25 and a
`final_div_factor` of 10000.

## TheLineNamesTheThreeRatesAndThePeak

With the base rate 0.5, a `div_factor` of 2 and a `final_div_factor` of 4, `describe()` returns
"one cycle from 0.25 to 0.5 at 0.25 of 200 iterations, then to 0.125".

## ANegativeIterationIsFatal

`rate_at(-1)` stops the process with a report containing "iteration 0 or later". The death
check runs in a child process, so the case is in `Medium_OneCycleScheduleFatal`.

## TheCheckRefusesWhatRateAtCannotUse

`validate_one_cycle_schedule` fails with `InvalidDescription` for a total of 0 ("cycle of 0
iterations", "at least one"), a `pct_start` of 0, of 1 and of NaN ("pct_start", "(0, 1)"), a
`div_factor` of 0.5 ("div_factor of 0.5", "below 1") and a `final_div_factor` of infinity
("final_div_factor", "not finite").
