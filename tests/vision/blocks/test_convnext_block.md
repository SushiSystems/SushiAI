# tests/vision/blocks/test_convnext_block.cpp

Suites: `Small_BlockConvNeXt`, `Medium_BlockConvNeXt`. The `Medium` case waits on a device.

Tests `ConvNeXtBlock` and `make_convnext_block_node`.

## AZeroLayerScaleReturnsTheInput

A zero branch gain leaves the input exactly.

## TheFiltersAreDepthwise

The filters are [3, 3, 2] and the sample shape is kept.

## TheFactoryRefusesAnEvenWindow

`{"kernel": 4}` fails with `'kernel'` and "odd".

## TheInputGradientMatchesCentralDifferences

The gradient of the map through the block with GRN matches central differences.
