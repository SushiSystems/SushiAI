# tests/vision/blocks/test_patch_embed.cpp

Suites: `Small_BlockPatchEmbed`, `Medium_BlockPatchEmbed`. The `Medium` case waits on a device.

Tests `PatchEmbed`.

## RegisterTokensComeBeforeThePatches

Filters that keep the top-left and bottom-right pixel of each 2 by 2 patch of the values 1
to 16 give the register (7, 8), then (1, 6), (3, 8), (9, 14) and (11, 16).

## TheShapeCountsRegistersAndPatches

[8, 6, 1] with patch 2 and three registers is [15, 2]; a height of 7 is refused.

## TheInputGradientMatchesCentralDifferences

The gradient of the image through the patches and a register matches central differences.
