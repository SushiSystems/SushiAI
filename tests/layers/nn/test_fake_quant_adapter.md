# tests/layers/nn/test_fake_quant_adapter.cpp

Suites: `Medium_FakeQuantWidths` (4 and 8 bits) and `Medium_FakeQuantAdapter`.

The reference is the float layer over values rounded on the host with `std::nearbyint`, in FLOAT64.
The `[2, 3]` weight and the `[2, 3]` input are fixed, so no seed is needed.

## TheOutputIsTheFloatLayerOverRoundedValues

The output equals `Q(W) Q(x) + b`, with one weight scale per output and one input scale.

## TheGradientIsTheStraightThroughOne

Nothing clamps under these scales, so the weight and bias gradients of the quantised layer equal
those of the plain layer at `Q(W)` over `Q(x)`.

## ALearnedScaleTakesTheStepGradient

Each weight scale's gradient is the sum of `dy/dQ(w) * (round(w/s) - w/s)` over its row, times
`1 / sqrt(3 * 7)`.

## AnOffsetGridRoundsTheInput

With an unsigned 4-bit input grid and an offset of two steps below zero, the input is rounded onto
`offset + s * {0..15}`.

## FitsTheScalesAndMergesTheRoundedWeight

A state with zero scales reports unfitted. `fit_scales` writes `max|w| / 127` per output and the
larger end of the range over 127 for the input; `merge_into` then leaves the weight on its grid.

## ACalibratingTraceRunsTheFloatLayer

A trace that collects ports runs the float operator and reports the layer's input and its adapter.

## AGroupedConvolutionTakesAQuantisationButNoLoRA

A two-group convolution traces with a fake quantisation and refuses a LoRA pair.
