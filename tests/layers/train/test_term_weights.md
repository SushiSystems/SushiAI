# tests/layers/train/test_term_weights.cpp

Suites: `Small_FixedTermWeights`.

Tests the constant weights of a composite.

## OnlyAWeightOtherThanOneEmitsANode

A weight of 1 returns the loss value itself; a weight of 0.5 emits one node; no leaf is declared.
