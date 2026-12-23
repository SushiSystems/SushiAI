# tests/applications/programs/source/test_classification_report.cpp

Suites: `Medium_ClassificationReport`.

Tests the calibration part of `report_classes` of `classification_report.hpp` through
`run_inference_file`. Each case writes a two-layer classifier of six features over the four classes
of the `rings` data into a folder of its own, trains it for two epochs with `run_training_file`,
and reports the checkpoint the run wrote. The cases build and run a compiled step, so the suite is
medium.

## ACalibratedCopyCarriesItsTemperatureIntoTheNextReport

A report with `--calibrate` prints the scores at temperature 1, fits one, and writes a copy whose
single annotation is a positive `calibration.temperature`. A report of that copy prints its scores
"from the checkpoint".

## AModelThatEndsInSoftmaxIsNotCalibrated

The same weights under a model whose last row is `softmax` are reported without a calibration line.
With `--calibrate` the report fails with `InvalidDescription`, "ends in softmax", and writes
nothing.

## ViewsNeedImagesAndNoCalibration

The `rings` data is a vector of six features. A report with views and `--calibrate` fails naming
`--calibrate`; with views alone it fails naming `--tta`, because the model reads no images, or
because the build has no vision. The views themselves are tested in `tests/vision/inference`.
