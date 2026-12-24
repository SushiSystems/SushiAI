# tests/vision/detect/yolox/test_yolox_layout.cpp

Suites: `Small_YoloxLayout`.

Tests `derive_yolox_layout` over port extents of a 64 by 64 input.

## DerivesTheStrideOfEachLevel

Grids of 8 by 8 and 4 by 4 give strides 8 and 16, with the batch and classes of level 0.

## RefusesUnequalStrides

A grid of 8 by 4 has another stride along H than along W and is refused, naming the level.

## RefusesABoxPortOfAnotherWidth

A box port of 5 channels is refused.

## RefusesAnotherClassCountPerLevel

A level with another class count than level 0 is refused, naming the level.
