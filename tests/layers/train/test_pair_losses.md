# tests/layers/train/test_pair_losses.cpp

Suites: `Medium_PairLosses`.

Tests `train/pair_losses.hpp` on three pairs.

## InfoNceIsTheSymmetricCrossEntropy

The value is the mean of the row and column cross entropy of the diagonal.

## SigLipSumsTheSigmoidLossOfEveryPair

The value is the sum of log(1 + exp(-z x)) over every pair, over the rows.
