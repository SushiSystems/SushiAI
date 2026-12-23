# tests/vision/inference/test_test_time_augmentation.cpp

Suites: `Small_TestTimeAugmentation`.

Tests `detect_with_views` and `score_with_views` of `test_time_augmentation.hpp` with host
detectors and scorers, so no model is compiled.

### OneViewReturnsItsBoxesUnchanged

Without mirroring, the box of the one view comes back with its score.

### AViewAndItsMirrorFuseIntoTheSameBox

The detector boxes the bright pixels, so the mirrored view reports a mirrored box. Restored and
fused, the two give the box of the image.

### DifferingViewsFuseByScore

Two views report different boxes; the fused corners are the score-weighted means.

### ClassProbabilitiesAreAveraged

Mirroring swaps two logits, so the averaged softmax of 0 and ln 3 is one half each.

### DenseMapsAreAveragedInImagePositions

The mirrored map is mirrored back, so each position keeps the sigmoid of its own logit.

### RefusesViewsThatDoNotMatchTheScales

One scale with no detector is refused.
