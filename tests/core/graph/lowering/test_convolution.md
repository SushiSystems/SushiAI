# tests/core/graph/lowering/test_convolution.cpp

Suites: `Small_ConvolutionLowerings`, `Small_ConvolutionRow`, `Medium_ConvolutionLowering`.

Tests `K_CONVOLUTION_LOWERINGS` and its six rows. The pass that writes these nodes is tested in
`tests/core/graph/test_convolution_fusion.cpp`; here the nodes are built by hand and run.

## TheTableHoldsExactlyTheRowsTheHeaderNames

The table has as many rows as the header names (six).

## EachRowPairsItsOperationWithItsLowering

One row per entry, in the order the header writes them, with no scratch rule.

## TheDeviceGivesTheHostsValues

Rows: a 3x3 window alone, with a bias at stride 2, with a SiLU, with a Mish, with a leaky ReLU,
and a 1x1 window.
One graph holds the forward and both gradients over a [2, 9, 8, 4] image and five filters. The
operands are integers from -3 to 3, so every sum is exact in FLOAT32 and the device must write the
values of `HostEvaluator` to the last bit. The SiLU row allows 16 unit roundoffs of the largest
output, for its exponential, its addition and its division, and the Mish row 32. Each case first checks that the expected
values are not all zero.
