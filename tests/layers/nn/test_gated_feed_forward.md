# tests/layers/nn/test_gated_feed_forward.cpp

Suites: `Medium_GatedFeedForward`, `Small_GatedFeedForward`.

Tests `NN::GatedFeedForward`.

## ComputesTheGatedProduct

Over a [N, 1, D] input the output equals `down(silu(gate(x)) * up(x))` computed on the host.

## TheInputGradientMatchesCentralDifferences

The gradient of the input is right with the GELU gate.

## AModelFileRowNamesItsGate

A `gated_ffn` row builds; an unknown activation is refused.
