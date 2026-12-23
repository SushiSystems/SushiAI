# tests/layers/train/test_contrastive_objective.cpp

Suites: `Medium_ContrastiveObjective`, `Small_ContrastiveObjective`.

Tests `Train::ContrastiveObjective` with InfoNCE and SigLIP.

## TheGradientMatchesCentralDifferences

With adjacent views the gradient of the loss matches central differences.

## DescentLowersTheLoss

Twenty gradient steps on the embeddings lower the loss.

## RefusesASectionItCannotBuildFrom

Two outputs without a partner, a `bias` for InfoNCE and unknown `positives` are refused.
