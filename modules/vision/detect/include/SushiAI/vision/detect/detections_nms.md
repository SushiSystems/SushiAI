# modules/vision/detect/include/SushiAI/vision/detect/detections_nms.hpp

## LabelMode, ClassMode

`LabelMode::MultiLabel` lets an anchor contribute every class above the confidence threshold,
`BestClass` its highest alone; a NaN score ranks below every number. `ClassMode::ClassAware`
suppresses within a class and `ClassAgnostic` across classes.

## NMSConfig

The defaults are the settings of a validation run, and an inference caller states its own.

| Field | Default |
| --- | --- |
| `confidence_threshold` | 0.001, `K_VALIDATION_CONFIDENCE` |
| `iou_threshold` | 0.7 |
| `label_mode` | `MultiLabel` |
| `class_mode` | `ClassAware` |
| `max_detections` | 300, `K_MAX_DETECTIONS` |
| `max_candidates` | 30000 |
| `class_offset` | 7680 pixels |
| `criterion` | `IoU` |
| `distance_exponent` | 0.6, read by `DistanceIoU` only |

## suppress_overlaps

Greedy suppression. The boxes are visited by falling score, equal scores by ascending index, and a
box is kept when its `measure_suppression` against every box kept before it is at most the
threshold. A measure equal to the threshold therefore survives, and a measure that is not a number
suppresses the later box. A row whose score is 0 is never kept and removes nothing.

The four-argument form is the six-argument form under `SuppressionCriterion::IoU`. Both stop the
process on boxes that are not `[N, 4]` for `[N]` scores, and the six-argument form on a criterion
outside the enumeration.

## select_nms_detections

Takes `[B, A, 4]` centre-and-size boxes, `[B, A, C]` scores and their `PredictionShape`, and writes
one `[n, 6]` array per image. Each image goes through four steps:

1. Every anchor and class pair the label mode lets in, whose score exceeds the confidence
   threshold, becomes a candidate. An equal score is dropped.
2. Above `max_candidates`, the best scores stay, equal scores by anchor and then by class.
3. The candidates are suppressed as corner boxes. Under `ClassAware` a box is first shifted along
   both axes by its class index times `class_offset`, so boxes of different classes lie apart and
   one pass serves every class. `class_offset` has to exceed the input side.
4. The first `max_detections` survivors are written, unshifted, best score first. The pass stops
   there, since no later row can enter the output.

`InvalidDescription` comes back for an extent that is not positive, arrays that do not hold the
extents, a threshold outside `[0, 1]` and a limit below 1.

The second form takes `LabelledBoxes`: rows that already carry one class and its probability, with a
count for each image. Step 1 then only drops the scores at or below the threshold, and the label mode
is not read. An image may have no row. A decoder that reads the best class of each anchor from the
device, as those of `vision/inference` do, has no table of every class to pass on.
