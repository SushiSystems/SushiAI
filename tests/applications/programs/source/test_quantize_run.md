# tests/applications/programs/source/test_quantize_run.cpp

Suites: `Small_QuantizeRun` and `Medium_QuantizeRun`, in `sushiai_programs_tests`.

## ReadsTheCommandLine

Two files, `--training`, `--output` and `--force` are read back.

## RefusesACommandLineItCannotRead

A missing weight file, a missing `--training`, a flag with no value and an unknown flag are
refused.

## AQuantisedFloatClassifierKeepsItsAccuracy

A float classifier of the four rings reaches 90% and is quantised to 8 bits with no training:
three layers over eight batches. Its inference with rounded weights and activations is within 2
points of the float one, over the same 256 rows.

## InferenceRefusesWeightsWithoutFittedScales

Inference with the quantisation hooks and the float weights refuses with "no fitted".
