# tests/vision/inference/test_tta_config.cpp

Suites: `Small_TTAConfig`.

Tests `tta_config.hpp`.

### MirroringDoublesTheViews

Three scales make 6 views with mirroring and 3 without.

### RefusesUnusableViews

No scale, a scale of 0 and a stride of 0 are refused.

### ScaledSizesAreMultiplesOfTheStride

Scale 1 keeps 28 by 28. 640 at 0.83 and 1.17 becomes 544 and 736 at stride 32, and a side that
rounds to 0 strides becomes one stride.
