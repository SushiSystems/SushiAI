# tests/core/graph/lowering/test_detection_loss.cpp

Suites: `Small_DetectionLossLowerings`, `Small_DetectionLossRow`, `Medium_DetectionLossSums`.

The reference of each sum is the same formula in primitive operations, which
`tests/support/detection_loss_graphs.hpp` traces and compiles on the same engine in FLOAT64. The 12
anchors hold assigned and unassigned ones, and targets apart from their predictions.

## TheTableHoldsExactlyTheRowsTheHeaderNames

`K_DETECTION_LOSS_LOWERINGS` has one row for each of the four operations.

## EachRowPairsItsOperationWithItsLowering

Each row names its operation and its function, takes no scratch rule, and is the row
`find_lowering` returns.

## TheBoxSumOfDistancesEqualsItsPrimitiveOperations

One bin a side: the boxes are distances, and the loss has its box sum alone.

## BothSumsOfBinsEqualTheirPrimitiveOperations

Five bins a side: the distances are the means of the bins, and the second sum is the cross entropy
of the bins.

## TheLogisticSumEqualsItsPrimitiveOperations

60 logits in (-6, 6) with targets and weights of both signs.

## ALogitPastTheExponentialsRangeKeepsAFiniteLoss

Logits of 2000 and -2000, whose exponentials overflow a double. The loss is 0 where the target agrees
and 2000 where it does not, and the gradient is 0, 1 or -1.
