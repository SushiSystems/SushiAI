# tests/vision/detect/yolox/test_simota_assigner.cpp

Suites: `Small_SimOTAAssigner`. The cases run on plain arrays, so no case needs a device.

Tests `SimOTAAssigner` on one image over a 1 by 4 grid of stride 10. A box starts far from every
truth, so its IoU is 0 until a case places it.

## ATruthTakesAsManyCellsAsItsIouSumRoundedDown

A truth of 20 by 10 over boxes of IoU 1 and 0.5 has an IoU sum of 1.5, so it takes one cell, the
cheapest one.

## ATruthWithTwoExactCellsTakesBoth

Two boxes of IoU 1 give a sum of 2 and both cells.

## TheClassScoreDecidesBetweenCellsOfOneIou

Of two cells of IoU 0.5, the one scoring 0.81 beats the one scoring 0.25, and its target score is
its IoU, 0.5.

## AContestedCellGoesToTheCheaperTruth

Two truths take one cell. It goes to the truth whose box it predicts exactly, with that truth's
class and box.

## APaddingRowTakesNoCell

A row whose valid flag is 0 takes no cell.

## RefusesACentreRadiusOfZero

`make` refuses a `center_radius` of 0 and names the key.
