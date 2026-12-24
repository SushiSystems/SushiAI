# tests/vision/detect/yolox/test_yolox_target_leaves.cpp

Suites: `Small_YoloxAnchors` and `Small_YoloxTargetLeaves`. The cases run on plain arrays.

Tests `build_yolox_anchors` and `build_yolox_target_leaves` against arrays worked by hand.

## ListsEveryCellWithItsCentre

A 2 by 2 grid of stride 8 and a 1 by 1 grid of stride 16 give five cells: their column and row,
their pixel centres at `(g + 0.5) * stride` and their strides.

## WritesTheMatchedCellInCells

One matched cell of a 1 by 2 grid of stride 8. Its box target is the box over the stride, its L1
target is the centre over the stride less the cell and the log of the side over the stride, and
every weight but the objectness one is 0 on the other cell. An unmatched cell holds the box
`[0, 0, 1, 1]`.

## AnImageWeightScalesTheWeights

An image weight of 0.5 halves every weight and leaves the targets and the foreground count.

## RefusesWeightsForAnotherBatch

Two weights for one image are refused.
