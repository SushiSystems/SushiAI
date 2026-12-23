# tests/vision/inference/test_step_views.cpp

Suites: `Medium_StepViews`.

Tests `step_views.hpp` on the 16 by 16 anchor detector of `detector_files.hpp`, saved and loaded
back.

### DetectorRunsTheModelAtItsOwnSize

Compiled at 32 by 32 with two images, the detector writes one row list per image, and the same
image gives the same rows.

### ScorerReadsTheMapOfItsSize

The raw head at 32 by 32 is a 16 by 16 map of 14 values.

### RefusesImagesOfAnotherSize

An 8 by 8 image is refused by a view compiled at 16 by 16.
