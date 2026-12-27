# modules/vision/detect/include/SushiAI/vision/detect/average_precision.hpp

The validation metric. Detections are matched to ground truth at ten IoU thresholds, the matches of
every image are accumulated, and one table comes out with precision, recall, AP50 and AP50-95 per
class and their means. The metric is COCO's (Lin et al., *Microsoft COCO*, ECCV 2014) in its
interpolation at 101 recall points and its ten thresholds; the matching rule and the reading of
precision and recall differ from COCO's evaluator and are stated below. The IoU and the thresholds
are float32 and everything after them is double.

## The constants

`K_IOU_THRESHOLDS` holds 0.5 to 0.95 in steps of 0.05, as the float32 values nearest to them.
`K_RECALL_POINTS` is 101 and `K_CONFIDENCE_POINTS` is 1000. `K_METRIC_EPS`, 1e-16, enters the
divisor of an F1 score, so a point where precision and recall are both 0 scores 0.

## match_detections

Takes one image: `[N, 6]` detection rows, `[M, 4]` ground-truth boxes in the same frame and `[M]`
classes. It writes `[N, K_IOU_THRESHOLD_COUNT]` flags, 1 where the detection is a true positive at
that threshold.

Each detection claims one box: the box of its own class it overlaps most, the later one of two
equal overlaps. Then, at each threshold, the detections are visited in row order, and one whose
overlap reaches the threshold takes its box unless an earlier row holds it. Three consequences
follow, and the tests pin each:

- A detection whose box is taken stays unmatched. It is not offered its second-best box.
- A box goes to the first detection that reaches the threshold, not to the one of largest IoU.
- A detection of another class never matches, whatever its overlap.

`InvalidDescription` comes back for detections that are not whole rows, a box count and a class
count that disagree, a negative ground-truth class, a score that is not finite, a detection class
that is not a whole number in `[0, 2^24)`, and flags that do not hold ten values per detection. A
box coordinate that is not finite is not refused: such a row overlaps nothing and counts as a false
positive.

## integrate_precision

The area under a precision envelope. The curve starts at recall 0 with precision 1, passes through
the given points and drops to precision 0 at its last recall. Each precision is raised to the
largest one at a higher recall, the result is read at 101 recall points by linear interpolation,
and the 100 trapezoids are summed left to right.

At its last recall the curve is already at 0, so a detector that finds every box scores
0.99 + 0.01 / 2 = 0.995 and not 1. An empty curve falls from 1 to 0 and gives 0.5. Two arrays of
different length are refused; whether recall never decreases is not checked.

## AveragePrecision

`add_image` checks one image as `match_detections` does, matches it and stores the scores, the
classes and the flags of its detections, the classes of its boxes and the distinct classes among
them. A refused image leaves the accumulator as it was. The caller passes detections that went
through the validation confidence and the per-image limit, in the frame of the boxes; the class
applies neither. `clear` drops every image and `image_count` returns how many were added.

`summarize` returns one row per class that has ground truth, in ascending class index. A class with
detections and no ground truth gets no row and no share of a mean. A class with ground truth and no
detections gets a row of zeros, which enters every mean. With no ground truth at all the table has
no rows and the four means are 0.

For a class with both, the detections are ranked by falling score, equal scores in the order they
were added, and recall and precision are accumulated down the ranking at each threshold.
`integrate_precision` gives the ten areas; `ap50` is the one at IoU 0.5 and `ap50_95` their mean.

One confidence serves every class. Recall and precision at IoU 0.5 are sampled at 1000 confidences
from 0 to 1, by linear interpolation between the scores of the ranking: above the best score recall
is 0 and precision 1, below the worst the last values hold. The F1 scores of the classes are summed
at each point and averaged over the 50 points on either side, the end values repeated past the ends.
The point of the largest result, the lowest of equals, is the one every row's `precision` and
`recall` are read at.

The four means are the means of the rows. `ClassMetrics::images` counts the images that hold a box
of the class and `instances` counts its boxes.

**Cost.** The accumulator holds one float, one `int64` and ten bytes per detection, one `int64` per
box and one `int64` per distinct class of each image. `summarize` sorts the detections once; a class
with detections costs ten passes over them and two curves of 1000 points.

`Small_AveragePrecision` in `tests/vision/detect/test_average_precision.cpp` compares each part with
values derived by hand.
