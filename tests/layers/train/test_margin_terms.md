# tests/layers/train/test_margin_terms.cpp

Suites: `Medium_MarginTerms`, `Small_MarginTerms`.

Tests the CosFace and ArcFace terms inside `ClassLossObjective` over float64 cosines; the gradient is checked by central differences.

## CosFaceSubtractsTheMargin

The loss is the cross entropy of the scaled cosines with the margin taken off each label.

## ArcFaceWidensTheTargetAngle

A label below the switch angle becomes `cos(theta + m)`; one past it falls linearly as `c - m sin m`.

## RefusesAScaleOfZeroAndAWideAngle

A scale of 0 and a margin of 2 radians are refused.
