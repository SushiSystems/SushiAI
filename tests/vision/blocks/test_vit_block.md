# tests/vision/blocks/test_vit_block.cpp

Suites: `Small_BlockViT`, `Medium_BlockViT`. The `Medium` case waits on a device.

Tests `ViTBlock` and `make_vit_block_node`.

## AZeroLayerScaleReturnsTheInput

Zero gains on both branches leave the input exactly.

## OutputShapeIsTheInputShape

[4, 4] is kept.

## TheFactoryRefusesAGridThatDoesNotFill

Three tokens with rotary positions fill no grid, and the row says so.

## TheInputGradientMatchesCentralDifferences

The gradient of four tokens through attention, 2D positions and the MLP matches central
differences.
