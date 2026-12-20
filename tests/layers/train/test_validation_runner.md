# tests/layers/train/test_validation_runner.cpp


Suite: `Medium_ValidationRunner`.

Tests `Train::ValidationRunner` of `validation_runner.hpp` over a real evaluation step. The model
is a linear classifier whose weight is zero and whose bias is `(1, 0, 0)`, so it predicts class 0
for every row, and the data is `Data::SyntheticClassification`, whose labels go round the classes:
row `r` of the whole set has the label `r mod 3`. The expected accuracies are counted by hand from
that rule.

## AlteredDataset

Forwards to a dataset and reports a batch count of its own, or fails every `read` with
`InvalidFile` when told to. Its name is `altered`.

## Medium_ValidationRunner, predict_class_zero

The fixture builds the evaluation graph of the classifier with a cross entropy objective, creates
its state, writes the weights through `predict_class_zero`, compiles the evaluation step, and
generates two batches of four rows with five features and three classes.

## TheAccuracyIsTheMeanOverTheBatches

The first batch has the labels 0, 1, 2, 0, so two of its four rows are class 0: an accuracy of
0.5. The second has 1, 2, 0, 1: 0.25. The runner returns their mean, 0.375.

## ASecondRunMeasuresTheSame

Two calls of `run()` return the same accuracy, so a run leaves nothing behind that changes the
next.

## OnlyTheReportedBatchesAreMeasured

A wrapper that reports one batch gives 0.5, the accuracy of the first batch alone.

## ADatasetWithNoBatchIsRefused

A wrapper that reports no batch makes `make` return `InvalidDescription` naming the dataset.

## TheFailureOfAReadIsReturned

A wrapper whose `read` fails makes `run()` return that `InvalidFile` with the dataset's message.
