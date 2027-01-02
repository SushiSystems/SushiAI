# detect

The module has four parts: the root, which holds what the detection families share, in namespace
`SushiAI::Vision::Detect`; `free/`, which holds the anchor-free path of YOLO26, in
`SushiAI::Vision::Detect::Free`; `anchor/`, which holds anchor-box detection, in
`SushiAI::Vision::Detect::Anchor`; and `yolox/`, which holds the YOLOX task, its decoding and its
training assignment, in `SushiAI::Vision::Detect::Yolox`. Headings below name each header with its folder, so `free/`,
`anchor/` and `yolox/` headers carry the prefix and root headers keep their bare names.

The parts of a detector's training and inference that run on the host over plain arrays: anchor
grids, box coding, IoU, label assignment, the leaves a masked loss reads, both postprocess paths
and the validation metric. Every unit is a function or a small class over `SushiRuntime::span`,
with the shape written in its comment. Nothing here reaches an engine, SYCL or `graph/lowering`,
so every unit is tested without a device.

The module depends on `failure` (`Status`, `Result`, `SA_FAIL_IF`, `SA_FATAL_IF`) and on `config`
(`Config::Value`, which `anchor/anchor_task.hpp` reads and writes), and privately on `hash`, for the
splitmix64 sequence of `anchor/seeded_sequence.hpp`. It adds no IR operation, so nothing in it waits for a lowering. The requirements are sections 2, 4 and 7 of
the yolo26 spec in the version history; the rulings that put label assignment on the host and ask
for both validation heads are in `docs/design/PROGRAMME/README.md`.

Each unit's page states the method it implements and names the paper it comes from. The rules of the
shape-ratio units and of `yolox/` are in
[`TRAINING_RULES.md`](../../../docs/design/VISION/TRAINING_RULES.md). "The reference" below is
Ultralytics at commit `ce1399439b93c490b648b55dedd0a6334f0199da`, run by
`tools/reference/export_yolo26_reference.py`: the tests compare with the numbers it wrote, and no
code of it is in the module. Arithmetic is float32 unless a page says otherwise; the build compiles
with `-ffp-contract=off`, so no multiply and add is fused.

| Header | Holds |
| --- | --- |
| `free/anchors.hpp` | `FeatureLevel`, `K_POINT_VALUES`, `count_anchors`, `make_anchors`, `scale_points` |
| `level_rows.hpp` | `LevelPlacement`, `join_level`, `split_level` |
| `free/anchor_leaves.hpp` | `AnchorLeaves`, `build_anchor_leaves` |
| `box_format.hpp` | `xyxy_to_xywh`, `xywh_to_xyxy` |
| `free/box_coding.hpp` | `decode_xyxy`, `decode_xywh`, `encode_distances`, `scale_boxes` |
| `iou.hpp` | `intersection_over_union`, `complete_iou`, the elementwise forms, `pairwise_iou` |
| `iou_gradient.hpp` | `K_ASPECT_TRADE_OFF_EPS`, `BoxGradient`, `complete_iou_gradient` |
| `top_k.hpp` | `select_top_k` |
| `float_order.hpp` | `first_non_finite`, `ranks_above` |
| `ground_truth.hpp` | `GroundTruthRows`, `GroundTruthBatch`, `pad_ground_truth`, `scale_boxes` |
| `free/assigner_config.hpp` | `AssignerConfig` and the two branch presets |
| `assignment.hpp` | `Assignment` |
| `free/assigner.hpp` | `AssignerInputs`, `TaskAlignedAssigner` |
| `free/distribution_expectation.hpp` | `expect_distances`, `fill_distribution_projection` |
| `free/distribution_targets.hpp` | `K_DISTRIBUTION_MARGIN`, `fill_distribution_weights` |
| `free/head_contract.hpp` | the `K_DETECT_*` port, branch and bias names, `detect_port_name`, `detect_class_bias` |
| `free/free_task.hpp` | `K_FREE_TASK_TYPE`, `FreeTask`, `read_free_task`, `write_free_task`, `one_to_many_assigner_config`, `one_to_one_assigner_config` |
| `free/target_leaves.hpp` | `TargetLeafInputs`, `TargetLeaves`, `build_target_leaves`, `K_SAFE_BOX` |
| `detection_row.hpp` | The six columns of a detection, `K_MAX_DETECTIONS`, `K_VALIDATION_CONFIDENCE` |
| `prediction_shape.hpp` | `PredictionShape` |
| `labelled_boxes.hpp` | `LabelledBoxes`, `check_labelled_boxes` |
| `detections_topk.hpp` | `count_top_detections`, `select_top_detections`, `keep_confident_detections` |
| `suppression_criterion.hpp` | `K_DEFAULT_DISTANCE_EXPONENT`, `SuppressionCriterion`, `measure_suppression` |
| `detections_nms.hpp` | `LabelMode`, `ClassMode`, `NMSConfig`, `suppress_overlaps`, `select_nms_detections` |
| `weighted_box_fusion.hpp` | `WeightedBoxFusionOptions`, `fuse_weighted_boxes` |
| `box_merger.hpp` | `BoxMerger` |
| `box_merger_choice.hpp` | `make_fusion_box_merger`, `make_suppression_box_merger` |
| `suppression_section.hpp` | `SuppressionKeys`, `SuppressionSection`, `read_suppression_section`, `write_suppression_section` |
| `average_precision.hpp` | `K_IOU_THRESHOLDS`, `ClassMetrics`, `MetricsSummary`, `match_detections`, `integrate_precision`, `AveragePrecision` |
| `batch_average_precision.hpp` | `add_batch` |
| `anchor/anchor_size.hpp` | `AnchorSize`, `shape_iou` |
| `anchor/anchor_layout.hpp` | `AnchorLayout`, `validate_anchor_layout` |
| `anchor/head_options.hpp` | `HeadCoding`, `HeadOptions`, `HeadShape`, `NetworkSize`, the entry constants, `validate_head`, `count_head_channels`, `count_head_rows` |
| `anchor/head_decode.hpp` | `decode_head` |
| `anchor/head_training_options.hpp` | `BoxLoss`, `ObjectnessTarget`, `HeadTrainingOptions`, `validate_head_training` |
| `anchor/head_truth.hpp` | `validate_head_truth` |
| `anchor/head_delta.hpp` | `HeadDelta`, `check_box_delta`, `compute_head_delta` |
| `anchor/head_cost.hpp` | `HeadCost`, `measure_head_cost` |
| `anchor/anchor_clustering.hpp` | `ClusteringOptions`, `AnchorClustering`, `cluster_anchors` |
| `anchor/anchor_count.hpp` | `CountOptions`, `CountTrial`, `AnchorCountChoice`, `choose_anchor_count` |
| `anchor/head_assignment.hpp` | `assign_anchors_to_heads` |
| `anchor/anchor_fit.hpp` | `FitOptions`, `AnchorFit`, `measure_anchor_fit` |
| `anchor/assignment_thresholds.hpp` | `AssignmentThresholds`, `derive_assignment_thresholds` |
| `anchor/anchor_review.hpp` | `AnchorVerdict`, `ReviewOptions`, `AnchorReview`, `review_anchors` |
| `anchor/anchor_plan.hpp` | `AnchorPlanOptions`, `AnchorPlan`, `plan_anchors` |
| `anchor/anchor_task.hpp` | `K_ANCHOR_TASK_TYPE`, `AnchorTaskHead`, `AnchorTask`, `read_anchor_task`, `write_anchor_task` |
| `anchor/target_assignment.hpp` | `TargetAssignment`, `AssignmentInput`, `AssignmentRule` |
| `anchor/shape_ratio_assignment.hpp` | `K_DEFAULT_RATIO_LIMIT`, `K_DEFAULT_NEIGHBOUR_OFFSET`, `ShapeRatioOptions`, `validate_shape_ratio_options`, `ShapeRatioAssignment` |
| `anchor/assignment_section.hpp` | `AssignmentRuleKind`, `AssignmentChoice`, `read_assignment_section`, `writes_assignment_section`, `write_assignment_section` |
| `anchor/shape_ratio_delta.hpp` | `K_MAX_BALANCED_LEVELS`, `ShapeRatioDeltaInput`, `ShapeRatioFactors`, `ShapeRatioLoss`, `objectness_balance`, `derive_shape_ratio_factors`, `validate_shape_ratio_delta`, `build_objectness_targets`, `measure_shape_ratio_loss`, `compute_shape_ratio_delta` |
| `anchor/head_training_section.hpp` | `K_ANCHOR_OBJECTIVE_TYPE`, `read_head_training_section`, `write_head_training_section` |
| `anchor/seeded_sequence.hpp` | `Detail::SeededSequence` |
| `yolox/yolox_head_contract.hpp` | the `K_YOLOX_*` port role names and channel counts, `K_YOLOX_PRIOR_PROBABILITY`, `yolox_port_name`, `yolox_prior_bias` |
| `yolox/yolox_task.hpp` | `K_YOLOX_TASK_TYPE`, `YoloxTask`, `read_yolox_task`, `write_yolox_task` |
| `yolox/yolox_decode.hpp` | `YoloxLevel`, `YoloxDecoded`, `decode_yolox`, `make_yolox_nms_config`, `select_yolox_detections` |
| `yolox/yolox_layout.hpp` | `YoloxPortExtents`, `YoloxGrid`, `YoloxLayout`, `derive_yolox_layout` |
| `yolox/yolox_anchors.hpp` | `YoloxAnchors`, `build_yolox_anchors` |
| `yolox/simota_config.hpp` | `SimOTAConfig`, `validate_simota_config` |
| `yolox/simota_assigner.hpp` | `SimOTAInputs`, `SimOTAAssigner` |
| `yolox/yolox_target_leaves.hpp` | `YoloxTargetLeaves`, `build_yolox_target_leaves` |

## anchor/shape_ratio_delta.hpp

The loss of one head level under the shape-ratio assignment, and its delta. A slot decodes its
offsets as `2 * sigmoid - 0.5` and its sides as `(2 * sigmoid)^2` times the anchor. The box term
is one minus the complete IoU against the record's box; objectness is a cross-entropy against the
complete IoU clamped at 0, weighted by a balance taken from the level count (4, 1, 0.4 for three
levels; 4, 1, 0.25, 0.06, 0.02 up to five); the class term is a one-hot cross-entropy when there
is more than one class. The gains `box_gain`, `class_gain` and `objectness_gain` of the training
section (0.05, 0.5, 1) are scaled by three over the level count, the classes over 80 and the
input area over 640 squared. The delta is the loss's gradient times minus the batch, as the
anchor objective's loss expects; `compute_shape_ratio_delta` returns the loss with it, so a caller
that needs both validates the level once. Validation also refuses two assignments to one slot of one cell
and a head value that is NaN or infinite.

## anchor/shape_ratio_assignment.hpp

`ShapeRatioAssignment` implements `AssignmentRule`: it writes, per head, the list of
`(image, slot, row, col, box target, class)` a loss reads. Every value is in grid units: a
truth's centre `g = (x * W, y * H)`, its size `(w * W, h * H)`, an anchor's size the same.

A slot's anchor takes a truth when `max(r, 1 / r) < ratio_limit` for `r` the ratio of truth
to anchor on both sides; `ratio_limit` defaults to 4. Each taken anchor is assigned in the
truth's cell and in each neighbour its centre lies near. On each axis, with `f` the fraction of the
centre's coordinate and `o = neighbour_offset`, 0.5 by default:

| Neighbour | Taken when |
| --- | --- |
| The lower one, left or above | `f < o` and the grid has it |
| The upper one, right or below | `f > 1 - o` and the grid has it |

The box target is `g` minus the cell's column and row, and
the truth's size. When two truths take the same slot of the same cell, the one whose
`shape_iou` with the slot's anchor is higher keeps it, the lower truth row on a tie. The list
is ordered by image, slot, row and column.

A task section selects the rule under `"assignment"`:
`{"rule": "shape_ratio", "ratio_limit": 4.0, "neighbour_offset": 0.5}`. Without the member the
rule is `best_shape`, the assignment `compute_head_delta` makes, and the writer leaves the
member out. `ratio_limit` must be finite and above 1, `neighbour_offset` finite and in
[0, 0.5]. `compute_head_delta` does not read the choice yet.

## suppression_section.hpp

[`include/SushiAI/vision/detect/suppression_section.md`](include/SushiAI/vision/detect/suppression_section.md) describes it.

The YOLOX, anchor-free and anchor task sections read and write their `suppression` object
through it; the anchor task uses the `WithoutThreshold` form.

## yolox/yolox_head_contract.hpp

The role names of the three ports of a YOLOX head level, "classes", "boxes" and "objectness", the
channel counts of the last two, and the probability 0.01 that the class and objectness biases
start from as a logit, `log(p / (1 - p))`. `DecoupledHead` in `vision/blocks` takes its port names
and biases from here, so the head and `decode_yolox` agree.

## yolox/yolox_task.hpp

[`include/SushiAI/vision/detect/yolox/yolox_task.md`](include/SushiAI/vision/detect/yolox/yolox_task.md) describes it.

## yolox/yolox_decode.hpp

[`include/SushiAI/vision/detect/yolox/yolox_decode.md`](include/SushiAI/vision/detect/yolox/yolox_decode.md) describes it.

## yolox/yolox_layout.hpp

`derive_yolox_layout` reads the `[N, H, W, C]` extents of the three ports of each level and the
input size, and returns each level's grid and stride with the batch and class count. The decoder
and the training objective both take their levels from it, so both refuse the same models.

## yolox/simota_assigner.hpp

`SimOTAAssigner` matches truth boxes to cells by the SimOTA of the YOLOX paper, over the cells that
`build_yolox_anchors` lists in `decode_yolox` order. A cell is a candidate when its centre
`((col + 0.5) * stride, (row + 0.5) * stride)` lies inside a truth box or within `center_radius`
strides of the box centre. Its cost against a truth is the class cross entropy of
`sqrt(class * objectness)` plus `iou_weight` times `-log(IoU + 1e-8)`. A truth takes as many
candidates as the sum of its `candidate_topk` best IoUs rounded down, at least 1: first the cells
for which both conditions hold, cheapest first, then the others. A cell two truths take goes to the
one that ranks it first by the same order. The class target of
a matched cell is its box's IoU at its class. `SimOTAConfig` holds the three settings
(2.5, 10, 3.0), which a model file states under `task.assignment`.

## yolox/yolox_target_leaves.hpp

`build_yolox_target_leaves` turns an `Assignment` into the arrays the YOLOX loss reads over every
cell: box targets in cells, the L1 targets of the raw box outputs, the objectness and class
targets, a weight per term and the foreground count of the batch, at least 1.

## free/anchors.hpp

[`include/SushiAI/vision/detect/free/anchors.md`](include/SushiAI/vision/detect/free/anchors.md) describes it.

## level_rows.hpp

[`include/SushiAI/vision/detect/level_rows.md`](include/SushiAI/vision/detect/level_rows.md) describes it.

## free/anchor_leaves.hpp

[`include/SushiAI/vision/detect/free/anchor_leaves.md`](include/SushiAI/vision/detect/free/anchor_leaves.md) describes it.

## box_format.hpp

[`include/SushiAI/vision/detect/box_format.md`](include/SushiAI/vision/detect/box_format.md) describes it.

## free/box_coding.hpp

[`include/SushiAI/vision/detect/free/box_coding.md`](include/SushiAI/vision/detect/free/box_coding.md) describes it.

## iou.hpp

[`include/SushiAI/vision/detect/iou.md`](include/SushiAI/vision/detect/iou.md) describes it.

## iou_gradient.hpp

[`include/SushiAI/vision/detect/iou_gradient.md`](include/SushiAI/vision/detect/iou_gradient.md) describes it.

## top_k.hpp

[`include/SushiAI/vision/detect/top_k.md`](include/SushiAI/vision/detect/top_k.md) describes it.

## float_order.hpp

[`include/SushiAI/vision/detect/float_order.md`](include/SushiAI/vision/detect/float_order.md) describes it.

## ground_truth.hpp

[`include/SushiAI/vision/detect/ground_truth.md`](include/SushiAI/vision/detect/ground_truth.md) describes it.

## free/assigner_config.hpp

[`include/SushiAI/vision/detect/free/assigner_config.md`](include/SushiAI/vision/detect/free/assigner_config.md) describes it.

## assignment.hpp

[`include/SushiAI/vision/detect/assignment.md`](include/SushiAI/vision/detect/assignment.md) describes it.

## free/assigner.hpp

[`include/SushiAI/vision/detect/free/assigner.md`](include/SushiAI/vision/detect/free/assigner.md) describes it.

## free/distribution_expectation.hpp

[`include/SushiAI/vision/detect/free/distribution_expectation.md`](include/SushiAI/vision/detect/free/distribution_expectation.md) describes it.

## free/distribution_targets.hpp

[`include/SushiAI/vision/detect/free/distribution_targets.md`](include/SushiAI/vision/detect/free/distribution_targets.md) describes it.

## free/head_contract.hpp

The names an anchor-free head publishes and its training reads: the copies `one2many` and
`one2one`, the roles `boxes` and `scores`, a port `<copy>.level<l>.<role>` from
`detect_port_name`, the branches `cv2`, `cv3`, `one2one_cv2` and `one2one_cv3`, and the index 2 of
the biased convolution that ends each branch. `detect_class_bias` returns the start of a last
class bias, `log(5 / classes / (640 / stride)^2)`; a last box bias starts at 1. The head in
`vision/blocks` and the facts and bias start in `vision/training` both read this header, so
neither depends on the other.

## free/free_task.hpp

[`include/SushiAI/vision/detect/free/free_task.md`](include/SushiAI/vision/detect/free/free_task.md) describes it.

## free/target_leaves.hpp

[`include/SushiAI/vision/detect/free/target_leaves.md`](include/SushiAI/vision/detect/free/target_leaves.md) describes it.

## detection_row.hpp

[`include/SushiAI/vision/detect/detection_row.md`](include/SushiAI/vision/detect/detection_row.md) describes it.

## prediction_shape.hpp

[`include/SushiAI/vision/detect/prediction_shape.md`](include/SushiAI/vision/detect/prediction_shape.md) describes it.

## labelled_boxes.hpp

`LabelledBoxes` holds boxes that already carry one class and its probability: a count of rows for
each image, then the centre-size boxes, the scores and the classes of every image in order. A decoder
that knows the classes that pass writes it in place of a `[B, A, C]` table, and
`select_nms_detections` and `select_top_detections` each take it. `check_labelled_boxes` refuses a
negative count and arrays the counts do not give.

## detections_topk.hpp

[`include/SushiAI/vision/detect/detections_topk.md`](include/SushiAI/vision/detect/detections_topk.md) describes it.

## suppression_criterion.hpp

[`include/SushiAI/vision/detect/suppression_criterion.md`](include/SushiAI/vision/detect/suppression_criterion.md) describes it.

## detections_nms.hpp

[`include/SushiAI/vision/detect/detections_nms.md`](include/SushiAI/vision/detect/detections_nms.md) describes it.

## weighted_box_fusion.hpp

`fuse_weighted_boxes` merges the `[n, 6]` rows of several views of one image (Solovyev et al.,
2021). Rows are visited by falling score, ties in view order. A row joins the cluster of its class
whose box it overlaps most, above `iou_threshold` (0.55); otherwise it starts a cluster. A
cluster's box is the score-weighted mean of its rows and its score their mean times
`min(rows, views) / views`, so a box that only some views report loses score. With one view there
is nothing to fuse: the rows above `score_threshold` are returned by score, `max_detections` at most.

## box_merger.hpp and box_merger_choice.hpp

`BoxMerger` is what test-time augmentation merges views with. `make_fusion_box_merger` runs
`fuse_weighted_boxes`; `make_suppression_box_merger` pools the views and runs `suppress_overlaps`
within each class.

## average_precision.hpp

[`include/SushiAI/vision/detect/average_precision.md`](include/SushiAI/vision/detect/average_precision.md) describes it.

## batch_average_precision.hpp

[`include/SushiAI/vision/detect/batch_average_precision.md`](include/SushiAI/vision/detect/batch_average_precision.md) describes it.

## Failures of the free functions

The free functions follow one rule. A caller-allocated output span whose size the caller computes from the same extents is a precondition: `elementwise_iou`,
`pairwise_iou`, `xyxy_to_xywh`, `decode_xyxy`, `scale_points` and the like stop the process on a
wrong size. An array or an extent that a model or a dataset supplies is content: `count_anchors`,
`make_anchors`, `build_anchor_leaves`, `join_level`, `split_level`, `build_target_leaves`,
`derive_yolox_layout`, `build_yolox_target_leaves`, `SimOTAAssigner::assign`,
`pad_ground_truth`, `select_nms_detections`, `select_top_detections`,
`keep_confident_detections`, `match_detections`, `AveragePrecision::add_image` and
`TaskAlignedAssigner::assign` return a `Status`, and
`TaskAlignedAssigner::make`, `count_top_detections` and `integrate_precision` a `Result`.

## The anchor part

`anchor/` holds detection with anchor boxes, the family of YOLOv3, v4 and v7. It is written from
the behaviour the darknet yolo spec in the version history states in formulas (sections 4.4 and
5.5) and ports no code. A content failure comes back as a `Status` of `failure`; a call that breaks
a stated precondition stops the process through `SA_FATAL_IF`. Nothing in this part throws.

An anchor is stored as a fraction of the network input, so one layout serves every input size
and every grid. Pixels do not appear in this part.

## anchor/anchor_size.hpp

[`include/SushiAI/vision/detect/anchor/anchor_size.md`](include/SushiAI/vision/detect/anchor/anchor_size.md) describes it.

## anchor/anchor_layout.hpp

[`include/SushiAI/vision/detect/anchor/anchor_layout.md`](include/SushiAI/vision/detect/anchor/anchor_layout.md) describes it.

## anchor/head_options.hpp

[`include/SushiAI/vision/detect/anchor/head_options.md`](include/SushiAI/vision/detect/anchor/head_options.md) describes it.

## anchor/head_decode.hpp

[`include/SushiAI/vision/detect/anchor/head_decode.md`](include/SushiAI/vision/detect/anchor/head_decode.md) describes it.

## Training an anchor head

### HeadTrainingOptions, compute_head_delta

`anchor/head_training_options.hpp` holds the thresholds, the box loss, the objectness target and
the weights. `compute_head_delta` in `anchor/head_delta.hpp` reads a head's
`[B, H, W, A * (5 + C)]` output and the truths and writes a delta of the same shape; training
descends along `-delta`. The steps are those of SPEC 4.6. `X, Y, O, P_c` are a slot's offsets,
objectness and class probabilities as `decode_head` reads them, so under `Activated` they are
the published entries themselves.

Step 1, every slot. `best` is the largest IoU of the slot's decoded box with a truth of the
image. The slot is ignored when `best > ignore_threshold` and some `P_c > class_gate`.

```
dO = object_weight * (0 - O)
ignored, One:      dO = 0
ignored, BestIoU:  dO = max(dO, object_weight * (best - O))
```

Step 2, every truth. The slot of the truth's best anchor is assigned at the truth's cell when
the head owns that anchor, and below a `match_threshold` of 1 so is every other slot of the head
whose anchor's `shape_iou` with the truth exceeds the threshold. For an assigned slot:

```
One:      dO = object_weight * (1 - O)
BestIoU:  dO = object_weight * (1 - O) only where dO is still 0
dP_c = (c == label ? 1 : 0) - P_c
```

When the delta of the truth's class is already non-zero, that class alone is rewritten. Step 3
runs below a `match_threshold` of 1: a slot with a non-zero `dO` divides its four box deltas by
its count of positive class deltas.

The box delta of an assigned slot adds to what the entries hold. One row per box loss and coding
supplies it:

| Box loss | Coding | Box delta |
| --- | --- | --- |
| `SquaredError` | `Logit` | `k * (target - entry)` per entry, `k = (2 - tw * th) * box_weight` |
| `CompleteIoU` | `Logit` | the gradient `g` of complete IoU at the decoded box: `g_x`, `g_y`, `g_w * exp(t[w])`, `g_h * exp(t[h])`, each times `box_weight` |
| `CompleteIoU` | `Activated` | `g_x`, `g_y`, `g_w`, `g_h`, each times `box_weight` |

`g` is `complete_iou_gradient` in the form `HeadTrainingOptions::box_gradient` names. The default
is `BoxGradient::Analytic`, the derivative of the measure. `BoxGradient::DarknetCompatible` is the
gradient of REPORT section 11, which the cfg importer sets on every head it reads. The field has
no effect under `SquaredError`.

A `CompleteIoU` component that is not finite adds 0, and with `max_delta` above 0 each is
clipped to `[-max_delta, max_delta]`. No row exists for `SquaredError` under `Activated`,
because the SPEC states no target for it. `check_box_delta` returns `InvalidDescription` for that
pair, and the `best_shape` rule asks it before a run starts; `compute_head_delta` stops the
process on the pair. Under `Activated` the delta is at the output of the logistic layer before the head; the
slope of that logistic belongs to that layer's backward pass.

The options hold no class weight. REPORT section 17 has Darknet's `cls_normalizer` act only
together with per-class counters, which this library does not have.

`assigned_row` and `assigned_class` record the truth of a slot's best anchor alone;
`assignments` and `iou_sum` count every assigned slot.

`validate_head_truth` in `anchor/head_truth.hpp` checks the truth a head is trained against. A
row counts when its `valid` flag is set; the list of an image ends at `max_boxes`, and no value
of a row ends it. It returns `InvalidDescription` naming the image, the row and the value for a
class outside the head's classes, a centre outside [0, 1) on either axis, and a width or height
that is not positive and finite.

`compute_head_delta` returns a `Status`. A truth comes from a dataset, so the delta returns what
`validate_head_truth` says about it and leaves `result` untouched. The caller's own arguments
are preconditions and stop the process: options that fail `validate_head` or
`validate_head_training`, an extent or a network side below 1, a coding, objectness target or
box loss without a row, and a head span whose length is not the shape's. Those are checked
before the truth, so a refused truth never hides one of them.

`test_detect_anchor_delta.cpp`, `test_detect_anchor_delta_iou.cpp` and
`test_detect_anchor_delta_activated.cpp` compute each expected value in double in the test, the
box gradient by a central difference that `tests/vision/detect/anchor/anchor_delta_support.hpp` defines once. An
objectness or class delta is held to 1e-6 absolute, a box delta to 1e-5 absolute plus 1e-5
relative. `test_detect_anchor_delta_gradient.cpp` runs both gradient forms through the delta of
one slot and holds the compatible form to the twelve dumped deltas of REPORT section 11 at 1e-4
relative. `test_detect_anchor_head_truth.cpp` covers each refusal of a truth row.

### HeadCost, measure_head_cost

`measure_head_cost` in `anchor/head_cost.hpp` reads a `HeadDelta` with the head's shape, options
and training options and returns the cost the head reports for one batch. No gradient is taken
of it. `B` is the batch size:

```
total   = sum of every squared delta entry / B
non_box = object_weight * sum of the squared non-box entries / B
box     = total - non_box
stored, SquaredError:  sum of every squared delta entry
stored, CompleteIoU:   box_weight * mean of (1 - IoU) over the assignments
                       + object_weight * sum of the squared non-box entries
```

The IoU term of `stored` is 0 when the head has no assignment, and no batch size divides
`stored`. The delta must hold `batch * height * width * slots * (5 + C)` values for some slot
count, and the batch, the grid and the class count must be positive.

`test_detect_anchor_cost.cpp` holds the four numbers to 1e-12 for a delta built by hand.

## Automatic anchoring

A new model gets its anchors from the label boxes of its dataset. Six functions each do one step,
and `plan_anchors` calls them in order. The rules are in SPEC sections 5.2 to 5.4. A box is an
`AnchorSize`: the width and height of a label as fractions of the network input.

| Step | Function | Gives |
| --- | --- | --- |
| Count | `choose_anchor_count` | Anchors per head: it grows from `min_per_head` while one more per head raises the mean best IoU by at least `min_gain` |
| Anchors | `cluster_anchors` | `count` anchors in ascending area, from a seeded clustering under `1 - shape_iou` and a refinement that cannot lower the fit |
| Heads | `assign_anchors_to_heads` | An `AnchorLayout`: runs of anchors in ascending area, the smallest to the smallest stride |
| Fit | `measure_anchor_fit` | Mean best IoU, best possible recall, the share of boxes whose best anchor no head owns, each anchor's share |
| Thresholds | `derive_assignment_thresholds` | `match_threshold` and `ignore_threshold` from the fit |
| Review | `review_anchors` | The fit of an existing layout, a proposal of the same counts, and `Keep` or `Propose`; it changes nothing |

A Darknet cfg is the source of truth for the heads of its model: pretrained weights are trained against the masks it states, so the importer uses a `mask=` as written and does not call `assign_anchors_to_heads`. `yolov4-tiny` shows the difference: its second head uses the mask 1,2,3 and leaves anchor 0 unused, where the split by area gives 0,1,2. `assign_anchors_to_heads` is the rule for a model with no cfg mask.

An imported model keeps the anchors, heads and thresholds of its file. `review_anchors` is the
call for such a model, and `plan_anchors` is the call for a model that has no anchors yet.

## anchor/anchor_plan.hpp

[`include/SushiAI/vision/detect/anchor/anchor_plan.md`](include/SushiAI/vision/detect/anchor/anchor_plan.md) describes it.

## anchor/anchor_task.hpp

[`include/SushiAI/vision/detect/anchor/anchor_task.md`](include/SushiAI/vision/detect/anchor/anchor_task.md) describes it.

## anchor/head_training_section.hpp

[`include/SushiAI/vision/detect/anchor/head_training_section.md`](include/SushiAI/vision/detect/anchor/head_training_section.md) describes it.

## Reference tensors the assigner tests read

`tools/reference/export_yolo26_reference.py` records the inputs and the five outputs of both of the
reference's assigners in `loss.sacp`. The inputs are:

| Tensor | Shape | Holds |
| --- | --- | --- |
| `one2many.assignment.input.scores` | `[1, 8400, 80]` | the class probabilities of the one-to-many branch |
| `one2many.assignment.input.boxes` | `[1, 8400, 4]` | its predicted boxes, corners in pixels |
| `one2one.assignment.input.scores` | `[1, 8400, 80]` | the same, one-to-one branch |
| `one2one.assignment.input.boxes` | `[1, 8400, 4]` | the same, one-to-one branch |
| `anchors.points` | `[8400, 2]` | the anchor points in pixels, the same for both branches |

`Medium_DetectAssigner.ReproducesTheReferenceOneToManyAssignment` and
`ReproducesTheReferenceOneToOneAssignment` run the assigner on them and compare all five outputs.
The padded ground truth is rebuilt from `batch.batch_idx`, `batch.cls` and `batch.bboxes` through
`pad_ground_truth`, and `Medium_DetectGroundTruth.PadsTheReferenceLabelsToItsTargetBoxes` checks
that rebuild against the target boxes and labels the reference wrote.

The fixture's fourth ground-truth box is 9.6 by 8 px, below `stride_val`. Enlarged, it contains
four anchors, all with a positive metric; unenlarged it contains none. The one-to-many
branch assigns it 4 anchors and the one-to-one branch 1, and both tests pin those counts. No two
positive metrics of the fixture are equal, and no box depends on a zero-metric candidate for its
`topk`, so the tie rule of `select_top_k` does not decide any row of this comparison.

## Reference rows the suppression test reads

The largest class score of the fixture is `1.9e-4`, below the validation confidence, so the
reference validator keeps no row of either head. Two tests pin that count, 0, one per path.

For a comparison with rows in it the exporter runs `non_max_suppression` on the one-to-many decode
a second time, with the validator's arguments and the confidence lowered to `1.8e-4`, and writes
the result as `one2many.suppressed.detections`, `[300, 6]`, in `forward.sacp`. `suppression` in
`MANIFEST.json` records the arguments and the counts: 1542 anchor and class pairs pass, and 300
rows are kept. `Medium_DetectPostprocess.SuppressionReproducesTheReferenceRows` runs
`select_nms_detections` at that confidence and compares.

Twelve kept rows share the last score with nine candidates the limit cut, and the reference's
`argsort` does not say which of the 21 come first. The test compares the score column in order and
the 288 rows above the last score as a set.

The comparison covers the candidate rows, the box conversion, the order and the 300-row limit. It
does not cover a removal or the class shift. No two candidates overlap above 0.7 (the largest IoU
is 0.59), so the reference removes nothing, and the 300 kept rows are all of class 56. The hand
tests cover both. Lowering the IoU threshold would make the reference remove rows, but the 1542
scores hold 282 distinct values and boxes of equal score overlap, so the surviving rows would
depend on the order `argsort` gives equal scores.

## Fixture location

`SushiAI/reference_files/reference_file.hpp` names a file by its path below
`SA_TEST_FIXTURE_DIR`, the `fixtures/` folder of the test program, here
`tests/vision/detect/fixtures/`. Without the file, a fixture test is reported as skipped with the
missing name. With the file present, every
tensor is read with `SA_READ_REFERENCE_OR_FAIL`, so a missing or renamed tensor fails the test.
