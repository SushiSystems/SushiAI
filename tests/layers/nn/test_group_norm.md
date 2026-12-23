# tests/layers/nn/test_group_norm.cpp

Suites: `Medium_GroupNorm`, `Small_GroupNorm`.

Tests `NN::GroupNorm`.

## NormalisesEachGroupOfEachSample

The output equals the host normalisation of every group of every sample, gain and shift applied.

## TheInputGradientMatchesCentralDifferences

The gradient of the input is right.

## AModelFileRowBuildsTheLayer

A `groupnorm` row builds and traces a model that keeps the shape.

## RefusesGroupsThatDoNotDivideTheChannels

Three groups of four channels are refused.
