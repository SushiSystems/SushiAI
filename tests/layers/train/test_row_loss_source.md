# tests/layers/train/test_row_loss_source.cpp

Suites: `Medium_RowLossSource`.

Tests that the row losses of a `RowLossSource` average to its objective's loss, by mining
every row with an `OhemObjective` and comparing the result with the objective alone.

## CrossEntropyRowsAverageToItsLoss

A cross entropy with class weights.

## MaskedRowsAreLeftOutOfTheMean

A row the type mask drops takes no part in either value.

## ClassLossRowsAverageToItsLoss

A focal loss, whose terms are summed per class.

## AveragedClassRowsAverageToItsLoss

A binary loss, whose terms are averaged over the classes.
