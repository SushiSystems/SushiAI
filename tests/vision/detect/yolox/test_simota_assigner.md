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

## TheIouWeightSetsWhatAnOverlapIsWorth

Cell 0 has an IoU of 0.5 and a score of 0.81, cell 1 an IoU of 1 and a score of 0.25. With one class
their costs are `-log 0.9 + w log 2` and `log 2`, which are equal at `w` = 0.85. The default weight of
3 takes cell 1 and a weight of 0.5 takes cell 0.

## ACentralCellComesBeforeACheaperOne

Over a truth of four cells with a radius of 0.6 strides, only the cells 1 and 2 are near the centre.
Cell 0 predicts the truth exactly and still loses to cell 1, whose IoU is 0.

## ATruthWithoutOverlapTakesTheLowestCellOfATie

Every cell has an IoU of 0 and one cost. The sum of the IoUs is 0, so the truth takes one cell, the
first.

## AContestedCellOfEqualTruthsGoesToTheLowerRow

Two rows of one box and one class want cell 0, which stays with row 0.

## TheCandidateCountLimitsTheIouSum

Two exact cells and a `candidate_topk` of 1 give a sum of 1 and one cell.

## ACentreOnTheBorderOfABoxIsOutside

The centres 5 and 15 lie on the sides of a box, farther from its middle than a radius of 0.25
strides. No cell is taken.

## ACentreOnTheBorderOfTheCentralSquareIsOutside

The centres 5 and 15 lie outside a narrower box and exactly half a stride from its middle, which is
the radius. No cell is taken.

## ACentreNearASmallBoxIsACandidate

A box of 2 by 2 holds no cell centre and still takes one, since cells are near it.

## EachImageReadsItsOwnRows

Two images with one truth each, matched exactly at cell 0 of the first and cell 3 of the second.
`join` puts the arrays of two rows behind each other.

## AnImageWithoutTruthHasNoForeground

With no truth row at all every flag is 0.

## APaddingRowTakesNoCell

A row whose valid flag is 0 takes no cell.

## RefusesACentreRadiusOfZero

`make` refuses a `center_radius` of 0 and names the key.

## RefusesALabelOutsideTheClasses

A valid truth of class 1 over one class is refused and named.

## RefusesArraysThatDoNotFitTheExtents

Three strides for four cells are refused.
