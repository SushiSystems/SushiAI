# tests/layers/train/test_class_loss_factories.cpp

Suites: `Registry/Small_ClassLossFactory`, `Small_ClassLossFactories`.

Tests the factories of `class_loss_factories.hpp` through `register_objectives` and
`make_objective`, over a batch of 4 and a model of 3 logits.

## BuildsItsObjective

Each row of the registry builds with its own keys, reports its type as its name and requires one
role: `labels`, or `quality_targets` for varifocal.

## AnUnknownKeyIsRefused

A key the factory does not read is refused with the keys it does read.

## AnUnknownMarginTypeIsRefused

A `margin_type` other than `arcface` or `cosface` is refused.

## AMulticlassFocalLossRefusesAlpha

`alpha` balances the positive against the negative of one class, so only the multilabel mode takes
it.

## TheLogitAdjustedLossNeedsEveryClassCount

`class_counts` is required and each count is above 0, since its logarithm is the prior.
