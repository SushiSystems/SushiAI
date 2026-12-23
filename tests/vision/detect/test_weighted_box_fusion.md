# tests/vision/detect/test_weighted_box_fusion.cpp

Suites: `Small_WeightedBoxFusion`.

Tests `fuse_weighted_boxes` of `weighted_box_fusion.hpp` at its default options, IoU 0.55.

### OneViewIsReturnedByScore

Two overlapping boxes of one view both stay, highest score first.

### OverlappingBoxesOfTwoViewsAreAveragedByScore

The fused corners are the score-weighted means and the score the mean of the two.

### ABoxOfOneViewOnlyLosesScore

A box that one of two views does not report keeps half its score.

### ClassesDoNotMix

Two equal boxes of two classes stay two rows.

### RefusesUnusableInputs

A row length that is no multiple of 6, an IoU threshold of 1.5 and a limit of 0 are refused.
