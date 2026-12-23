# tests/vision/blocks/test_squeeze_excite.cpp

Suites: `Small_BlockSqueezeExcite`, `Medium_BlockSqueezeExcite`. The `Medium` cases wait on a device,
because the host evaluator has no spatial mean and no sigmoid.

Tests `SqueezeExcite`.

## AZeroExpansionHalvesTheMap

A zero second layer gates every channel by sigmoid(0), so the loss over the output equals the
loss of half the input.

## TheShapeIsKept

[4, 4, 8] is kept and another channel count is refused.

## TheInputGradientMatchesCentralDifferences

The gradient of the map through the pooled gate matches central differences.
