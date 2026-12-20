# tests/layers/train/test_watched_metric.cpp


Suite: `Small_WatchedMetric`.

Tests `Train::check_watched_metric`, `Train::watched_value` and `Train::split_name` of
`watched_metric.hpp`.

## K_NAMES, K_TRAINED, K_VALIDATED, names, watched, epoch_metrics

The objective of the cases measures `accuracy` and `f1`. `epoch_metrics` returns an epoch with a
training loss of 2, a training accuracy of 0.5 and f1 of 0.25, and, when asked, a validation split
that measured an accuracy of 0.75 only. `watched` names a value and its split.

## ASplitIsNamedAsItsRecordIs

The two splits are called `train` and `validation`.

## TheDefaultIsTheTrainingLoss

A default `WatchedMetric` names `loss` in the training split.

## TheTrainingLossIsAccepted, AMeasuredMetricIsAcceptedInEitherSplit

The training loss passes the check with no metric names at all. `f1` passes in the training split,
and in the validation split of a run that has one.

## TheValidationSplitOfARunWithoutOneIsRefused

`f1` in the validation split of a run without validation is `InvalidDescription` naming the
metric, the missing `'validation'` and the `'split'` key that avoids it.

## TheLossOfTheValidationSplitIsRefused

The validation split measures no loss, so watching it is `InvalidDescription` listing the metrics
that can be watched there.

## ANameTheObjectiveDoesNotMeasureIsRefused

`recall` is `InvalidDescription` naming it and the two metrics the objective measures.

## TheLossIsTheTrainingLossOfTheEpoch, AMetricIsReadFromItsSplit

The loss reads 2. `accuracy` reads 0.5 from the training split and 0.75 from the validation split
of the same epoch.

## AnEpochWithoutValidationGivesNothing

A validation metric of an epoch that ran no validation is an empty value, not a failure, so a run
that validates every second epoch goes on.

## ANameASplitLacksIsRefusedWithWhatItHolds

`f1` in a validation split that measured `accuracy` only is `InvalidDescription` naming the split,
the metric and what the split holds.
