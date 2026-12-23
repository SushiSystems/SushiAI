# tests/layers/nn/test_dora_adapter.cpp

Suites: `Medium_DoraAdapter`.

Tests `NN::DoraAdapter` on `Linear` and `Conv2d`.

## AtItsStartTheOutputIsTheBaseOutputBitForBit

With `lora_b` and `dora_magnitude` at zero the adapted convolution writes the same bits as the
base one.

## EachOutputTakesTheMagnitudeOfItsBaseRowPlusTheOffset

The output equals `(||W|| + d) / ||V|| V x + b` with `V = W + s B A`, computed on the host.

## AZeroBaseRowStaysFinite

A layer whose weight is zero writes its bias: the floor on the norms keeps the gain finite.
