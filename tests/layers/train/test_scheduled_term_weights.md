# tests/layers/train/test_scheduled_term_weights.cpp

Suites: `Small_ScheduledTermWeights`.

Tests the ramp arithmetic and the refusals of `ScheduledTermWeights`.

## RampsLinearlyBetweenItsEpochs

The weight holds up to the start epoch, moves linearly for the stated epochs and then holds.

## RefusesAnImpossibleRamp

A ramp of no epoch, a negative start and a negative weight are refused.
