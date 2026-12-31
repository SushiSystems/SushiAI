# tests/vision/training/test_free_class_loss.cpp

Suites: `Medium_FreeClassLoss`.

Tests the three classes behind `free_class_loss.hpp`. Each case builds the terms over two anchors of
two classes, sums them, differentiates the sum with respect to the logits and compares both with the
closed form. Anchor 0 is a positive of class 0; anchor 1 has a quality of 0.9 and no positive class.

### TheAssignedLossIsTheCrossEntropyAgainstTheScores

A section with no `class_loss` gives the cross entropy against the task-aligned scores, gradient
`sigmoid(x) - t`.

### VarifocalWeighsAPositiveByItsQualityAndANegativeByItsScore

At the default alpha 0.75 and gamma 2 the positive is `q` times its cross entropy against `q`, and
each negative `alpha p^2` times its cross entropy against 0, with the gradient through `p`.

### MatchabilityTargetsTheQualityPowerWithADetachedNegativeWeight

At the default gamma 1.5 the positive is the cross entropy against `q^1.5` with weight 1, and each
negative is weighted by `p^1.5` with no gradient through the weight.

### APositiveOfNoOverlapStaysAPositive

With an IoU of 0 the positive keeps the weight 1 of a positive.

### TheAssignedSumWeighsEachTerm

`emit_sum` of the default loss, which is `LOGISTIC_LOSS`, equals the sum of the cross entropies times
four weights, and so does its gradient.

### TheVarifocalSumWeighsTheTermsItEmits

Varifocal has no sum of its own, so `emit_sum` weighs and adds what `emit` returns. At gamma 0 a
negative is `alpha` times its cross entropy against 0.
