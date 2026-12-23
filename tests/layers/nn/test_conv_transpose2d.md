# tests/layers/nn/test_conv_transpose2d.cpp

Suites: `Medium_ConvTranspose2d`, `Small_ConvTranspose2d`.

Tests `NN::ConvTranspose2d`.

## SpreadsEachPixelOverItsWindow

The output of a 2 to 2 channel, 3x3, stride 2 layer with padding and output padding equals a host loop that spreads each pixel over its window.

## TheInputGradientMatchesCentralDifferences

The gradient of the input is right.

## AModelFileRowStatesItsOutputPadding

A `conv_transpose2d` row builds; an output padding of the stride is refused.
