# tests/vision/detect/anchor/test_shape_ratio_delta.cpp

Suites: `Small_DetectAnchorShapeRatioDelta`, `Medium_DetectAnchorShapeRatioDeltaFatal`.

Tests the loss, the objectness targets, the factors and the delta in
`modules/vision/detect/include/SushiAI/vision/detect/anchor/shape_ratio_delta.hpp`. Assignments
are written by hand, ordered as `AssignmentRule::assign` orders them.

## TheDeltaIsTheCentralDifferenceOfTheLoss

One image, two levels of two anchors each (4 by 4 and 2 by 2 cells, 3 classes, a 64-pixel
input), two truths: the first takes two neighbour cells of slot 0 on level 0, the second slot 1
of level 0 and slot 0 of level 1. Head logits follow `0.8 sin(0.37 i + 0.1)`. Every delta equals
minus the central difference of the level's loss by that logit, step 1e-3, within 2048 times
the float unit roundoff. The objectness targets stay at their base values, and so does the trade-off of each
complete IoU, which the loss holds constant under its derivative. The test measures each
assignment's trade-off once on the unshifted head, then replaces the box mean of every shifted
loss with a mean in double that uses those trade-offs as constants.

The next three cases share one fixture: level 2 of three, 2 by 2 cells of one anchor one cell
wide, one class, a 640-pixel input, zero logits and one assignment at cell (1, 0). The assigned
slot decodes to its truth exactly.

## TheObjectnessTargetIsOneAtTheAssignedSlotAndZeroElsewhere

The target of the assigned slot is 1 and every other target 0.

## TheObjectnessDeltaIsTheBalancedGapToTheTarget

The objectness factor is 1 x 1 x 3/3 x 0.4 over 4 slots, which gives a delta of 0.05 at the
assigned slot and -0.05 elsewhere.

## TheDeltaCountsTheAssignmentAndNamesItsTruthRow

The delta reports one assignment, and the assigned row of slot 2 is truth row 0.

## TheBalanceFollowsTheLevelCount

Three levels give 4, 1, 0.4; two, four and five levels read 4, 1, 0.25, 0.06, 0.02.

## TheFactorsDeriveFromLevelsClassesAndInputSize

Level 1 of two, 40 classes, a 320-pixel input: box 0.05 x 1.5, class 0.5 x 0.5 x 1.5,
objectness 1 x 0.25 x 1.5 x 1.

## RefusesAHeadOrAnAssignmentItCannotRead

An activated head fails with `InvalidDescription` and "logits"; a logit head whose size form is
`Exponential` fails with "squared_sigmoid"; an assignment to row 2 of a 2-row head fails with
"outside head 1".

Every other case gives its heads the size form `SquaredSigmoid`.

## RefusesTwoAssignmentsToOneSlot

Two records for slot 1 of cell (1, 0) fail with "two assignments" and the place named, both when
they sit side by side and when a third record stands between them.

## RefusesANonFiniteHeadValue

An infinity at value 11 fails with the head and the index named.

### AnImageWeightScalesTheLossAndTheDeltaOfItsImage

On the hand level an image weight of 0.5 halves every delta value and the total loss.

### ANegativeCompleteIoUGivesATargetOfZero

The truth of the hand level moves to 5 cells from its slot. The boxes share nothing and the centre
term makes the complete IoU negative, so the target is 0.

### TheBatchSizeScalesTheLossAndAgainTheDelta

Two hand levels in one batch, 8 slots of zero logits. Every cross-entropy is ln 2, which gives a
loss of 2 x 0.4 x ln 2. The delta multiplies the derivative of that loss by the batch once more:
2 x 2 x 0.4 / 8 x 0.5 = 0.1 at the assigned slot, and -0.1 in image 1.

### AnImageWeightLeavesTheOtherImagesAlone

Weights 1 and 0.5 leave the delta of image 0 at -0.1 and give -0.05 in image 1.

### TheClassDeltaIsTheGapToTheOneHotClass

Two classes on the hand level: the factor 0.5 x 2/80 over 1 x 2 values times a gap of 0.5 is
0.003125, above zero for the truth's class and below it for the other.

### OneClassHasNoClassTerm

The class loss and the class delta of the hand level are 0.

### ALevelWithoutAssignmentsTrainsItsObjectnessAlone

Without assignments the loss is 0.4 x ln 2, the box delta is 0 and the slot names truth row -1.

### ABoxWithoutAreaKeepsItsDeltasFinite

Width and height logits of -200 decode to sides of 0, where the slope of the aspect term is not a
number. Every delta is still finite.

### RefusesAnAssignmentToAClassOutsideTheHead

Class 1 on a head of one class fails with the class named.

### RefusesTargetsThatDoNotCoverTheSlots

Three targets for four slots fail with both counts.

### RefusesALevelItCannotWeigh

A missing layout, a head span one value short and a layout of six levels each fail with
`InvalidDescription`.

### ARefusedLevelLeavesItsResultsUntouched

An assignment to row 2 of a 2-row head is refused, and the delta and the targets keep the values
they held before the call.

### TheBalanceStopsOnALevelItHasNoWeightFor

Runs in `Medium_DetectAnchorShapeRatioDeltaFatal`, since a fatal check ends a child process. Level 3
of 3 and a count of 6 levels both stop it.

### TheDeltaReturnsTheLossItIsTheDerivativeOf

The loss `compute_shape_ratio_delta` returns equals what `measure_shape_ratio_loss` gives for the
targets of `build_objectness_targets`, in every mean and in the total.

### AWeightCountThatIsNotTheBatchIsRefused

Two weights for a batch of one fail with `InvalidDescription`, naming the image weights.
