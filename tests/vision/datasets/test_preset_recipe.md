# tests/vision/datasets/test_preset_recipe.cpp

## ANegativeCloseMosaicIsRefused

`validate_preset` refuses a negative `close_mosaic` with `InvalidDescription`.

## ItsChainComposesTheReferenceOrderBitForBit

The preset's chain draws four epochs of four images of different sizes with one seed, with mosaic
closed in the last epoch. The expected sample comes from the transform functions called in the
reference order on the sample's own generator: mosaic while it is open, then affine, colour jitter
and flip. Every image and mask holds the same bytes, and every class, box and polygon the same
values.
