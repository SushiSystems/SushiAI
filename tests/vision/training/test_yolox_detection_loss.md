# tests/vision/training/test_yolox_detection_loss.cpp


Suites: `Small_YoloxDetectionLoss`, `Medium_YoloxDetectionLoss` and `Medium_YoloxDetectionLossFatal`.
The first builds a graph and runs none, the last starts a child process.

Tests `emit_yolox_detection_loss` over float64 ports of one level of 1 by 2 cells, two classes:
cell 0 is matched, cell 1 is background, and the foreground count is 2.

### EachTermEqualsItsFormula

The box term is `(1 - IoU^2) / 2`, the objectness term the cross entropy of both cells over 2, the
class term the cross entropy of cell 0 against 0.6 and 0 over 2, and the L1 term the four absolute
differences of cell 0 over 2. The total is `5 * box + objectness + classes + l1`.

### ASwitchedOffL1TermIsZero

With the switch at 0 the L1 term is 0 and the total holds the other three.

### ThePortGradientsMatchNumericOnes

The analytic gradient of the box, objectness and class ports equals the numeric one.

### WithoutASwitchThereIsNoL1Term

`declare_level_without_l1` declares a level without the two L1 leaves and without a switch. The loss
has a total and no L1 id.

### ALeafThatIsMissingOrMisshapenStopsTheProcess

A level without its grid, and one whose grid is the one-channel box weight, each stop the process and
name the grid.
