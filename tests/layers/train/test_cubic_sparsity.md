# tests/layers/train/test_cubic_sparsity.cpp

Suite: `Small_CubicSparsity`.

Tests `Train::stage_sparsity`.

## OneStageDropsTheWholeShare

A schedule of one stage returns the share.

## TheStagesComposeToTheShare

Two stages of 0.8 drop 0.7 and then a third of the rest.

## RefusesAShareOrStageOutsideItsRange

A share of 1, stage 0 and stage 3 of 2 are refused.
