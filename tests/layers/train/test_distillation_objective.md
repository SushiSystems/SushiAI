# tests/layers/train/test_distillation_objective.cpp

Suites: `Medium_DistillationObjective`, `Medium_DistillationValue`, `Small_DistillationObjective`.

Tests `Train::DistillationObjective` over two rows of three logits, the teacher's in the role
`teacher_logits`. The `Medium_DistillationObjective` cases run for `forward_kl`, `reverse_kl` and
`gjs`.

## TheGradientMatchesCentralDifferences

The gradient of the loss matches central differences.

## ASumTakesADistillationTerm

`SumObjective::make` takes a distillation term: the objective says its batch alone feeds it.

## TheTeachersOwnLogitsCostNothing

The loss at the teacher's logits is 0.

## DescentLowersTheDivergence

Sixty gradient steps halve the loss.

## TheForwardLossIsTheScaledKullbackLeibler

At temperature 3 the loss is 9 KL(teacher || student) averaged over the rows.

## RefusesSettingsNoLossCanUse

A temperature of 0, an unknown loss, `pi` without `gjs` and `pi` of 1 are refused.
