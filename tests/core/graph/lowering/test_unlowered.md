# tests/core/graph/lowering/test_unlowered.cpp


Suites: `Small_Unlowered`, `Small_UnloweredPair`.

Tests the contents of `K_UNLOWERED`. That none of its operations has a lowering row is pinned by
`tests/core/graph/lowering/test_all.cpp`; this file pins which operations the list names.

## TheListNamesTheThreeSubTasksOfANode

The list has three entries: BATCHNORM_UPDATE_STATS, LAYER_NORM_DEVIATION and LAYER_NORM_APPLY.

## AStepOperationIsNotListed

Neither ADAMW_UPDATE nor EMA_UPDATE is in the list: both are declared with `Ops::step_op`.

## NoOperationIsListedTwice

One row per pair of positions, three in all: the two entries are different operations, so the
three entries are three operations.
