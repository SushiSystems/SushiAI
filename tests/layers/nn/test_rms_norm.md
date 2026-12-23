# tests/layers/nn/test_rms_norm.cpp

Suites: `Medium_RMSNorm`, `Small_RMSNorm`.

Tests `NN::RMSNorm`.

## DividesEachRowByItsRootMeanSquare

The output equals the gain times each element over the root mean square of its row.

## TheInputGradientMatchesCentralDifferences

The gradient of the input is right.

## AModelFileRowBuildsTheLayer

A `rmsnorm` row builds and traces a model that keeps the shape.

## RefusesAnEpsilonOfZeroAndAnUnknownKey

Both are refused at build time.
