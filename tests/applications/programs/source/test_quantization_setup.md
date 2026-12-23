# tests/applications/programs/source/test_quantization_setup.cpp

Suite: `Medium_QuantizationSetup`, at 4 and 8 bits, on the host backend.

## AQuantisedClassifierConvergesAndExportsItsGrid

A two-hidden-row classifier of the four rings (data seed 5) is trained in float for 30 epochs.
A second run starts from those weights with a `quantization` block of learned scales and offset
activation grids, calibrates the scales from its first batches and trains 15 epochs. The quantised
model classifies at least 0.9 of the rows at 8 bits and 0.8 at 4. `export --merge-adapters` then
writes plain weights whose every value of the first row is a whole multiple of its output's scale.
