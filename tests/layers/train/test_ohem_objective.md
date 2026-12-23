# tests/layers/train/test_ohem_objective.cpp

Suites: `Medium_Ohem`, `Small_Ohem`.

Tests `OhemObjective` over cross entropy and its factory over two rows of three classes.

## KeepsTheHarderRow

Keeping half of two rows gives the harder row's cross entropy and its gradient.

## BuildsAMinerOfItsLoss

The factory builds a miner that reports `ohem` and is fed from a batch.

## RefusesWhatItCannotMine

A mean squared error states no loss per row and a fraction of 0 is out of range.
