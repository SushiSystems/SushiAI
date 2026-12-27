# tests/vision/detect/yolox/test_yolox_target_leaves.cpp

Suites: `Small_YoloxTargetLeaves`. The cases run on plain arrays.

Tests `build_yolox_target_leaves` against arrays worked by hand.

## WritesTheMatchedCellInCells

One matched cell of a 1 by 2 grid of stride 8. Its box target is the box over the stride, its L1
target is the centre over the stride less the cell and the log of the side over the stride, and
every weight but the objectness one is 0 on the other cell. An unmatched cell holds the box
`[0, 0, 1, 1]`.

## AnImageWeightScalesTheWeights

An image weight of 0.5 halves every weight and leaves the targets and the foreground count.

## RefusesWeightsForAnotherBatch

Two weights for one image are refused.

## EachImageTakesItsOwnWeightAndMatches

Two images over the same two cells, the first matched at its second cell and the second at its
first, with the weights 1 and 0.5. Each row holds its own image's weight, the grid repeats, and the
foreground count is 2.

## ABatchWithoutAMatchDividesByOne

With no foreground flag set the count is 1, every objectness weight is 1 and the other weights and
the class targets are 0, although the assignment still holds a score.

## RefusesCellsTheAssignmentWasNotMadeOver

An assignment over two cells is refused with the anchors of three.
