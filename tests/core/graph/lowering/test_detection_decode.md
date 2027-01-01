# tests/core/graph/lowering/test_detection_decode.cpp

Suites: `Small_DetectionDecodeLowerings`, `Small_DetectionDecodeRow`, `Medium_DetectionDecode`,
`Medium_AnchorCoding`.

Every expected box is worked out by hand from values that are exact in FLOAT32, so the cases compare
for equality.

## TheTableHoldsExactlyTheRowsTheHeaderNames

`K_DETECTION_DECODE_LOWERINGS` has one row for each of the three operations.

## EachRowPairsItsOperationWithItsLowering

Each row is the one `find_lowering` returns, and no mixed policy narrows its operation.

## DistancesBecomeABoxAboutTheCentreOfTheirCell

One bin a side on a grid of 1 by 2 with a stride of 8. The distances 1, 1, 2, 2 about (0.5, 0.5) give
the corners (-0.5, -0.5) and (2.5, 2.5), which is the box 8, 8, 24, 24.

## EqualBinsStandForTheMiddleBin

Three equal bins have a mean of 1, so the box reaches one cell of 16 pixels to each side.

## TheSecondSlotOfTheSecondCellDecodesToItsHandValues

Two slots of two classes, each entry of the head the same. A logit of 0 is an offset of 0.5, which a
scale of 2 leaves at 0.5, a side of one anchor and a score of 0.25. An activated entry of 0.25 gives a
side of 4 * 0.0625 anchors. A plain offset of 0 leaves the centre on the corner of the cell.

## TheBestScoreIsTheLargestAndKeepsANaN

The first cell has the scores 0.125, 0.5 and 0.25. The second has a NaN ahead of two numbers.

## TopRowsTakesTheLowestPositionsOfATieAndRanksANaNFirst

Three of five per row: a tie of three values over two places, a row below 0, and a row where a NaN and
the first two zeros win, one of them negative.

## TopRowsOfALongRowEqualsAStableSort

1000 values of 101 kinds against `std::stable_sort`, 300 kept: the row is longer than a work-group and
the cut falls inside a tie.
