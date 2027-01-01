# tests/core/graph/test_convolution_fusion.cpp

Suites: `Small_ConvolutionFusion`, with one row per window, and `Small_ConvolutionFusionKept`.

The file covers `Graph::fuse_convolutions`. Each case traces one convolution of three filters over a
[2, 6, 5, 2] image with `GraphBuilder::conv2d`; the rows add the two gradients as the backward pass
writes them. No device is needed: the numeric cases run on `HostEvaluator`, which has a rule for
IM2COL and COL2IM and one for each fused convolution.

## AConvolutionAndItsGradientsReadTheImage

Rows: a 3x3 window alone, with a bias, with a bias and a SiLU at stride 2, with a bias and a
Mish, with a leaky ReLU, and a
1x1 window of stride 2. The pass writes three convolutions, and the graph holds no IM2COL, COL2IM or
MATMUL afterwards.

## TheRewrittenGraphGivesTheTracedValues

The same rows are evaluated before and after the pass on small integers of both signs. The output and
both gradients are equal, exactly, since every sum is an integer a double holds.

## AProductOverPixelsWithNoBiasStays

The windows of a 1x1 convolution of stride 1 are the image itself, so the plain product already reads
no copy.

## AProductOverPixelsTakesItsBiasAndActivation

With a bias and a SiLU behind it the same product becomes one node, which saves the kernels of both.

## AnActivationWhoseOperandIsObservedStays

The gradient of a SiLU reads what goes into the SiLU. The case observes that value; the convolution
takes the bias, writes the value, and leaves the SiLU as a node of its own.

## AnObservedMatrixOfWindowsStays

The convolution reads the image and the IM2COL stays for the reader outside the graph.

## AHalfConvolutionReadsTheImage

A HALF convolution with a bias and a SiLU becomes one node, as its FLOAT32 form does, and its result
stays HALF.

## ADoubleConvolutionStays

A FLOAT64 convolution keeps IM2COL and its product: SushiBLAS convolves HALF and FLOAT32.
