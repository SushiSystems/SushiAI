# tests/layers/train/test_class_targets.cpp

Suite: `Small_ClassTargets`.

Tests the multi-label and quality targets of `class_targets.hpp` on the host engine.

## MultiLabelTargetsCopyTheLabelsAndScoreMeanF1

The labels of 0 and 1 are copied into the leaf, and logits that are right everywhere score an F1
of 1.

## QualityTargetsTakeQualitiesInTheUnitInterval

Quality targets require `quality_targets`, copy values in [0, 1], refuse a quality above 1 and
add no metric.
