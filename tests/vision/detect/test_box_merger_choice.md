# tests/vision/detect/test_box_merger_choice.cpp

Suites: `Small_BoxMergerChoice`.

Tests the two `BoxMerger` kinds of `box_merger_choice.hpp` on two views: two overlapping boxes of
class 0 and one box of class 1.

### FusionMergerRunsWeightedBoxFusion

The fusion merger returns exactly the rows of `fuse_weighted_boxes()` at the default options.

### SuppressionMergerKeepsTheBestOfEachClass

The better box of class 0 and the box of class 1 stay; the other box of class 0 goes.

### SuppressionMergerHonoursTheLimit

A limit of 1 writes the best row only.

### SuppressionMergerRefusesUnusableInputs

A threshold of 1.5, a limit of 0 and a view of 3 values are refused.
