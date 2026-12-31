# tests/core/autograd/rules/test_detection_loss.cpp

Suites: `Small_DetectionLossRules`, `Medium_Autograd`.

The reference of each gradient is the one the rules of the primitive operations give for the same
formula, traced by `tests/support/detection_loss_graphs.hpp` in FLOAT64. A central difference is no
reference for the box loss: the weight of its aspect term is a constant of the derivative.

## TheTablePairsEachLossWithItsRule

`K_DETECTION_LOSS_RULES` holds the logistic loss, then the box loss.

## ATargetThatNeedsAGradientIsRefused

A parameter as the target of a logistic loss: `differentiate` returns `InvalidDescription` and names
the operation.

## ALogisticLossDifferentiatesUnderItsWeights

The gradient of twice the loss by 60 logits.

## TheBoxLossOfDistancesDifferentiatesAtEachSide

The gradient of twice the box sum by one distance a side. An unassigned anchor and an anchor whose
target does not touch its prediction are among the 12.

## TheBoxLossOfBinsDifferentiatesThroughBothSums

The gradient of twice the box sum plus three times the distribution sum by five logits a side.
