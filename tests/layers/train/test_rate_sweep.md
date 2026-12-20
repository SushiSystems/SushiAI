# tests/layers/train/test_rate_sweep.cpp


Suites: `Small_RateSweep`, `Small_RateSweepRate`, `Small_RateSweepOptions`,
`Medium_RateSweepFatal`.

Tests `Train::check_rate_sweep` and `Train::sweep_rate_at` of `rate_sweep.hpp`. The rate of step
`i` of `n` is `min_rate * (max_rate / min_rate)^(i / (n - 1))`.

## quartered_sweep, K_RATE_TOLERANCE

`quartered_sweep` runs five steps from `2^-8` to 1. Its ratio is 256 and its shares are 0, 1/4,
1/2, 3/4 and 1, so the rates worked by hand are `2^-8`, `2^-6`, `2^-4`, `2^-2` and 1. The shares
are exact. `K_RATE_TOLERANCE` allows four unit roundoffs: a power within one unit in the last
place is within two, and its product with the first rate adds one.

## TheDefaultsSweepFromATenMillionthToTenInAHundredSteps

Default options hold a first rate of `1e-7`, a last rate of 10, 100 steps and a stop factor of 4,
and the check accepts them.

## TheEndsOfTheSweepAreTheRatesStated

A sweep of seven steps from `3e-5` to 0.7 returns exactly `3e-5` at step 0 and exactly 0.7 at
step 6: the two ends are not computed through the power.

## AStepRunsAtTheGeometricRateOfItsShare

One row per step of `quartered_sweep`, each compared with its rate worked by hand.

## AnOptionOutsideItsRangeIsRefused

Eight rows, each one option outside its range: a first rate of 0 or NaN, a last rate equal to the
first or infinite, one step, a smoothing of 1 or below 0, and a stop factor of 1. Each is
`InvalidDescription` and names the option.

## TheSmallestSweepIsAccepted

Two steps and a smoothing of 0 pass the check.

## AStepOutsideTheSweepIsFatal

Step 5 and step -1 of a sweep of five steps stop the process and name the step.
