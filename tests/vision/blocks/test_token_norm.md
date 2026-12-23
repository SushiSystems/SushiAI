# tests/vision/blocks/test_token_norm.cpp

Suites: `Small_BlockTokenNorm`. Traces on the host; no case waits on a device.

Tests `TokenNorm`'s state.

## ALayerKindHoldsAGainAndABias

A trace of the layer kind over [1, 3, 4] declares `layer.weight` and `layer.bias` and no
RMS gain.

## AnRmsKindHoldsOnlyAGain

The RMS kind declares `rms.weight` alone.
