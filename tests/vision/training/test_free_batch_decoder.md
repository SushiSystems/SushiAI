# tests/vision/training/test_free_batch_decoder.cpp

Suites: `Small_FreeBatchDecoder`, `Small_FreeBatchDecoderNonFinite` and `Small_FreeBatchDecoderFacts`. No case needs a device.

The fixture is one image over two levels: 1 by 2 cells at stride 8, then 1 by 1 at stride 16,
so three anchors with centres (0.5, 0.5), (1.5, 0.5) and (0.5, 0.5) in grid units, and two
classes. The class logits 0, ln 3 and -ln 3 decode to 0.5, 0.75 and 0.25.

## ReadsSingleBinLogitsAsDistances

With reg_max 1 the box channels are the distances. Left, top, right, bottom of
(0.5 0.5 0.5 0.5), (1 0 1 0) and (0.5 0.5 1.5 1.5) give the centre-size boxes
(4 4 8 8), (12 4 16 0) and (16 16 32 32) in pixels.

## TakesTheExpectationOfFourBins

With reg_max 4, uniform bins on level 0 expect 1.5 per side, so (4 4 24 24) and
(12 4 24 24). Bin 2 at logit 50 on level 1 expects 2 per side, so (8 8 64 64).

## DecodeRowsKeepsAnchorsAboveTheFloor

The boxes of the first case under a floor of 0.5. The anchors' best classes are 1, 0 and 1 at 0.75,
0.75 and 0.5. The third equals the floor, so two rows stay, with the boxes (4 4 8 8) and (12 4 16 0).

## DecodeRowsCountsTheRowsOfEachImage

Two images. Of the first, the second cell of level 0 and the cell of level 1 pass; of the second, the
first cell of level 0. The counts are 2 and 1, and equal logits give the first class.

## DecodeRowsGivesARowForEachPassingClass

`LabelMode::MultiLabel` under a floor of 0.3. Both classes of each cell of level 0 pass, at 0.5 and
0.75, and of level 1 the second class at 0.5. The five rows repeat the box of a cell under each of
its classes.

## DecodeRowsOfNoAnchorAboveTheFloorIsEmpty

A floor of 0.9 above every class leaves a count of 0 and no box.

## MakeRefusesABatchBelowOne

`make` with a batch of 0 returns `InvalidDescription` naming the batch.

## RejectsAMissingLevel

One level against facts of two returns `InvalidDescription` naming the level count.

## RefusesNonFiniteBoxOutputsAndScores

Rows: a NaN box output at index 5 of level 0 and an infinite score at index 1 of level 1. Each
decode fails with `InvalidDescription` naming "level 0 box output 5" or "level 1 score 1".

## MakeRefusesFactsItCannotDecode

Rows, each failing with `InvalidDescription`: a `reg_max` of 0, a class count of 0 and no level,
which name the count they got ("reg_max 0", "0 classes", "0 levels"); a level of width 0, which
names "a feature level needs positive extents"; and a level of stride 0, which names "a positive
stride".
