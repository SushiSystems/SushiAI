# tests/layers/train/test_single_label_targets.cpp

Suite: `Small_SingleLabelTargets`.

Tests `SingleLabelTargets` of `single_label_targets.hpp`, which `cross_entropy` and the softmax
losses read their labels with.

## DeclaresTheLabelsAndAcceptsSoftLabels

The int32 labels are required with their class count and `soft_labels` is accepted.

## SoftLabelsReplaceTheOneHotRows

A batch without soft labels writes one-hot rows; one with them writes its shares.

## AccuracyCountsTheKeptRows

Of three rows only one has its largest logit at its label, so the accuracy is 1/3.
