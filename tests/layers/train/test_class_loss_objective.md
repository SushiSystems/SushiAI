# tests/layers/train/test_class_loss_objective.cpp

Suites: `EveryLoss/Medium_ClassLoss`, `Medium_ClassLoss`.

Tests `ClassLossObjective` of `modules/layers/train/include/SushiAI/train/class_loss_objective.hpp`
with every term of `class_terms.hpp`, over float64 logits of two rows and three classes. Each case
compiles the loss through `ClassLossProbe` of `class_loss_probe.hpp`, compares its value with the
formula written in the test and checks its gradient with `Autograd::check_full_jacobian`.

## GivesItsFormulaAndItsGradient

One row per term: soft binary, sigmoid focal, softmax focal, softmax, symmetric and generalised
cross entropy. The sigmoid rows average the six terms; the softmax rows sum each sample's terms
and average the two samples.

## VarifocalReadsTheQualityTargets

A positive class is weighted by its quality and a negative one by `0.75 p^2`.

## ClassWeightsAndLogitOffsetsActOnTheirClass

A class weight multiplies its class's term and a logit offset shifts that class's logit before the
softmax.

## ASampleWeightScalesItsRow

The sample weights 3 and 0.5 scale the loss of their rows; the mean still divides by the two rows.

## ASumAddsTwoClassLosses

A `SumObjective` of cross entropy and half a focal loss of gamma 0 gives 1.5 times the cross
entropy, with each term's leaves under its own prefix.
