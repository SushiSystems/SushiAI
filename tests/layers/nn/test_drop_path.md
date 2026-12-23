# tests/layers/nn/test_drop_path.cpp

Suites: `Medium_DropPath`, `Small_DropPath`.

Tests `NN::DropPath`.

## DropsOrRescalesAWholeSample

At a rate of 0.5 every sample is all zeros or all doubled, and both happen.

## EvaluationAndARateOfZeroPassTheInputThrough

Neither emits a node.

## AModelFileRowNeedsARateBelowOne

A `droppath` row builds; a rate of 1 is refused.
