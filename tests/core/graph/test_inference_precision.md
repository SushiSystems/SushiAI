# tests/core/graph/test_inference_precision.cpp


Suites: `Small_InferenceNarrow`, `Small_InferenceWide`, `Small_InferencePrecisionPolicy`.

Tests the policy `--precision fp16` runs a forward pass under. The oracle is the list in
the fusion and precision document in the version history.

## TheForwardPassComputesItInHalf

A product, an activation other than GELU, a sum of two tensors or a move of elements takes HALF.

## TheForwardPassKeepsItsType

An exponential, a root, a quotient, a row sum, a normalisation, GELU, a cast and a leaf keep
FLOAT32.

## AConvolutionOverThreeChannelsKeepsItsType

A fused convolution over 3 channels stays FLOAT32 and one over 24 takes HALF, since the matrix units load 8
HALF elements at a time.

## NothingWidensAndNoIntegerNarrows

A HALF result stays HALF and an int32 result stays int32.

## MakeRefusesATypeThatIsNoRealFloat

`make(Int32)` returns `InvalidDescription`.
