# tests/layers/train/test_hard_mining.cpp

Suites: `Medium_HardMining`.

Tests `emit_hardest_mean` through an `OhemObjective` over an objective whose row losses are its output and whose weights it states. Each value is computed by hand.

## KeepsTheLargestHalf

Half of six rows keeps 8, 5 and 4, and the gradient matches central differences.

## KeepingEveryRowIsTheirMean

A fraction of 1 gives the mean of every row.

## KeepsEveryTiedRow

Rows tied with the last kept loss are all kept, so the mean is their value.

## ARowOfNoWeightIsNotRanked

A row of weight 0 takes no place among the hardest and no share of the mean.

## NoWeightedRowGivesZero

A batch whose rows all weigh 0 has a loss of 0, not a NaN.
