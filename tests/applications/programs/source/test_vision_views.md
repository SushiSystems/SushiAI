# tests/applications/programs/source/test_vision_views.cpp

Suites: `Medium_VisionViews`.

Tests `vision_views.hpp` over the `tiny_yolo` fixture of `prepared_inference_harness.hpp`, with
initialised weights.

## ADetectionReportScoresTheMergedViews

The anchor report over one scale, plain and mirrored, states two views per image and still ends
with the mean average precision.

## ViewsWithoutABuiltModelAreRefused

A view is traced from the built model, so a report without one refuses the views, naming `--tta`.
