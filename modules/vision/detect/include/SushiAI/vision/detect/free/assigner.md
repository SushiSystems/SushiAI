# modules/vision/detect/include/SushiAI/vision/detect/free/assigner.hpp

## AssignerInputs

The arrays of one call with their extents written out: probabilities, predicted boxes as pixel
corners, anchor points in pixels and the padded ground truth. The spans are views; the caller keeps
the arrays alive for the call.

## TaskAlignedAssigner

Chooses which anchors train which box by task alignment (Feng et al., *TOOD*, ICCV 2021): an anchor
is good for a box when it already scores the box's class high and already predicts the box well.
`assign` handles one image after another, in five steps.

**Candidates.** An anchor is a candidate of a box when its point lies inside the box, more than 1e-9
pixels from every edge. A side below `stride_val` is first widened to it about the centre, so a box
smaller than a cell still has anchors to choose from. A row whose `gt_valid` is 0 has no candidates.

**Metric.** The overlap of a pair is the complete IoU of the original, unwidened box and the
prediction, at least 0. Its metric is `score^alpha * overlap^beta`, with the score of the box's
class. Both are 0 off the candidates.

**First selection.** Each box keeps its `topk` anchors of largest metric. The ranking runs over every
anchor, equal metrics by ascending index, and a place that falls to an anchor the box does not hold
is lost. A box with fewer than `topk` positive metrics can thus keep fewer anchors than `topk`.

**Contests.** An anchor several boxes hold goes to the valid box its prediction overlaps most, the
first of equals. The maximum runs over every valid box, including one that had not kept the anchor.

**Second selection.** When `topk2` differs from `topk`, each box then keeps the `topk2` anchors of
largest metric among those it still holds, ranked as in the first selection.

The target score of an anchor, in the class of its box, is

```text
metric * largest overlap of the box / (largest metric of the box + eps)
```

with both maxima over the anchors the box holds in the end. The best anchor of a box thus scores its
box's best overlap, and the others less in proportion to their metric. `Assignment` says what the
rows without a box hold.

**Refusals.** `assign` returns `InvalidDescription` for arrays that do not fit the extents, fewer
anchors than `topk` or `topk2`, and a valid box whose class is outside the classes; `assignment` is
untouched then. The values of the scores and boxes are not checked: `FreeAssignmentStage` refuses
those that are not finite before it calls this.

**Cost.** The `[M, A]` metric, overlap and holding arrays are members, so an image allocates nothing
once they have grown. The complete IoU runs on candidates only. Each valid box costs one
`O(A log topk)` selection.

`tests/vision/detect/free/test_assigner.cpp` holds the hand-worked cases, and two cases compare a
whole assignment with the fixture `yolo26/loss.sacp`.
