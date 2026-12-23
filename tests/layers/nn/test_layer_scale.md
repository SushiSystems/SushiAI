# tests/layers/nn/test_layer_scale.cpp

Suites: `Medium_LayerScale`, `Small_LayerScale`.

Tests `NN::LayerScale`.

## MultipliesEachChannelByItsGain

Every element equals the input times its channel's gain.

## TheInputGradientMatchesCentralDifferences

The gradient of the input is right.

## AModelFileRowStartsTheGainAtInitValue

The gain is a `Scale` parameter that starts at `init_value`, and a `layerscale` row builds.
