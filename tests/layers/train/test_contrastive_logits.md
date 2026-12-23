# tests/layers/train/test_contrastive_logits.cpp

Suites: `Small_ContrastiveLogits`, `Medium_ContrastiveLogits`.

Tests `Train::ContrastiveLogits`.

## PairingNamesThePartnerAndLeavesOutARowsOwnView

Adjacent views pair 2i with 2i+1 and leave out the diagonal; two outputs pair row i with row i.

## RefusesSourcesNoStepCanUse

An odd adjacent batch, a partner under adjacent views, none under two outputs and a temperature of 0 are refused.

## BothDirectionsHoldTheScaledCosines

The forward matrix holds cos(a_i, b_j) / 0.5 and the backward one its transpose.
