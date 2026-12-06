# tests/core/graph/lowering/test_norm.cpp


Suites: `Small_NormLowerings`, `Small_NormRow`.

Tests `K_NORM_LOWERINGS`. The normalized values are compared with host values in
`tests/core/graph/test_lowering/test_hand_values.cpp` and `test_batch_norm.cpp`, so this file
needs no device.

## TheTableHoldsExactlyTheRowsTheHeaderNames

The table has as many rows as the header names (six).

## EachRowPairsItsOperationWithItsLowering

One row per entry of the table, in the order the header writes them. Each names its operation and the
function the header declares. No row carries a scratch rule, and `find_scratch_rule` returns none
for each operation.
