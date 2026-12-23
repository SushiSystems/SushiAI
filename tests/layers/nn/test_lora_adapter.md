# tests/layers/nn/test_lora_adapter.cpp

Suites: `Medium_LoraAdapter`.

Tests `NN::LoraAdapter` on `Linear` and `Conv2d`.

## AZeroUpMatrixLeavesTheOutputBitForBit

With `lora_b` at zero the adapted convolution writes the same bits as the base one.

## ALinearAddsTheScaledLowRankUpdate

The output equals `W x + b + s B A x` with s = alpha / rank = 2, computed on the host.

## TheGradientThroughAnAdaptedConvolutionIsRight

The gradient of the input through an adapted convolution matches central differences.
