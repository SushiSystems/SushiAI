# tests/layers/train/test_metric_mean.cpp


Suite: `Small_MetricMean`.

Tests `Train::MetricMean` of `metric_mean.hpp`. Every expected mean is the arithmetic mean of the
values the case adds, worked by hand.

## one_metric

Returns a `Train::Metrics` holding the one metric it is given.

## AFreshMeanHoldsNoStep

A mean that has taken nothing counts 0 steps, reports a loss of 0 and lists no metric.

## TheLossIsTheMeanOfTheSteps

Losses of 1 and 3 give a count of 2 and a mean of 2.

## AMetricIsAveragedOverTheStepsThatMeasuredIt

Three steps, of which the first measures an accuracy of 0.5, the second nothing and the third 1.0:
the mean is `(0.5 + 1.0) / 2 = 0.75`, not the 0.5 a division by three steps would give.

## TheFractionFlagIsKept

A metric added with `is_fraction` true comes back with it true.

## TheMetricsKeepTheOrderTheyFirstCameIn

`recall` in the first step and `accuracy` in the second are listed in that order.

## ResetForgetsEveryStep

After `reset()` the count is 0, the loss 0 and no metric is listed.

## AMetricNameBeyondTheCapacityIsRefused

One step fills the eight places of a set. A second step with a ninth name is `InvalidDescription`
with "8 of the 8" in the message, and the count stays 1, so the refused step left nothing behind.
