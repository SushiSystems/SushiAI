# tests/layers/train/test_class_terms.cpp

Suite: `Small_ClassTerms`.

Tests the refusals of the term factories of `class_terms.hpp`. Their values and gradients are
tested through `ClassLossObjective` in `test_class_loss_objective.cpp`.

## AFocalLossRefusesValuesOutOfRange

A gamma below 0 or not finite and an alpha outside [0, 1] are refused.

## AVarifocalLossRefusesANegativeAlpha

A negative alpha is refused.

## TheNoiseTolerantLossesRefuseValuesOutOfRange

A `log_zero` of 0 and a `q` outside (0, 1] are refused.

## SigmoidTermsAverageAndSoftmaxTermsSum

A sigmoid loss averages a sample's classes, as multi-label training does; a softmax loss sums
them.
