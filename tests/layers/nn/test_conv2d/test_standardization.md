# tests/layers/nn/test_conv2d/test_standardization.cpp

Suites: `Medium_Conv2dStandardization`, `Small_Conv2dStandardization`.

Tests `Conv2d::weight_standardization` against filters standardised on the host.

## StandardisesEachOutputFilter

Each output of a 1x1 convolution equals the input times its standardised filter.

## StandardisesEachDepthwiseChannel

The depthwise path standardises the taps of each channel on their own.

## AModelFileRowStatesIt

A `conv2d` row with `weight_standardization` builds.
