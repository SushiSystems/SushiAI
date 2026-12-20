# tests/core/optim/test_gradient_centralization.cpp


Suite: `Small_GradientCentralization`.

Tests `Optim::GradientCentralization` and `Optim::make_gradient_centralization` on the fixture of
`transform_run.hpp`. Each unit holds two or four small integers whose mean is an integer, so
the sums, the means and the differences are exact in float32 and the comparisons are exact.

## EachUnitLosesItsMean

A `[2, 2]` gradient with units along axis 0: the rows 1, 3 and -2, 6 both have a mean of 2 and
become -1, 1 and -4, 4. `record` reports 2 tasks, the means and the subtraction, and
`centred_count` is 1.

## TheUnitsFollowTheUnitAxis

The same numbers laid out along axis 1, where the columns are the units: the result is
-1, -4, 1, 4.

## AMiddleAxisGathersItsUnitsOverEveryBlock

A `[2, 2, 2]` gradient with units along axis 1. Unit 0 holds the elements 1, 3, 5, 7 of both
blocks, a mean of 4; unit 1 holds 10, 20, 30, 40, a mean of 25. The result is
-3, -1, -15, -5, 1, 3, 5, 15.

## AVectorAndAUnitOfOneElementAreLeftAsTheyAre

A slot of one axis and a `[2, 1]` slot, whose units hold one element each, keep their
gradients; `record` reports 0 tasks and `centred_count` is 0.

## AStatedLayerShapeGivesAFlatParameterItsUnits

A parameter of four elements in one axis whose `original_shape` is `[2, 2]` is centred as the
matrix is.

## ADoubleSlotIsCentredToo

A float64 slot gives the same -1, 1, -4, 4.

## ItNamesItsTypeAndStatesNoUpdateScale

`type_name` is "centralize" and `update_scale` is null.

## WhatItCannotCentreIsRefused

`make` fails with `InvalidDescription` over no slot and for a matrix slot whose unit axis its
shape does not have ("unit axis 2").

## TheReaderBuildsItFromAnEntryWithNoKey, TheReaderRefusesAKey

`make_gradient_centralization` over `{}` gives a transform named
`K_GRADIENT_CENTRALIZATION_TYPE` that centres the matrix; over `{"axis": 0}` it fails with
"entry 4" and "'axis'".
