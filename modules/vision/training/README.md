# training

## Owns

The training of a detection model whose loss the graph cannot state as one expression: the loss
root that hands a host-computed delta to autograd, the objective of a model with anchor heads,
the two-pass step that computes the deltas between a forward-only run and the training
replay, the step of the anchor-free and YOLOX detectors that stops at the ports of the head so the
host assigns the targets, and the copy of a batch's detection roles into the ground truth those
steps read.
Everything is in namespace `SushiAI::Vision::Training`. The behaviour is in sections 4.6 to 4.8
of the darknet yolo spec in the version history.

The delta itself and its reported cost belong to `vision/detect`, part `anchor/`
(`compute_head_delta`, `measure_head_cost`). This module only carries them into a graph.

It also owns the three objectives of semantic segmentation, `pixel_cross_entropy`, `dice` and
`focal_tversky`, which a batch alone can feed and `Train::Trainer` therefore drives. Their intent is
`docs/design/DATASETS/README.md`, section "Segmentation".

## Depends on

- `train`, for `Objective`, `TrainingStep` and the graph builders.
- `vision/detect`, for the anchor layout, the head options, the delta, the cost and
  `GroundTruthBatch`.
- `vision/segment`, for the confusion matrix, the two metrics read from it, the class pick
  and `K_DEFAULT_IGNORE_INDEX`.
- `data`, for `Batch`, `TargetDescription` and the role names.
- `graph`, `nn`, `optim` and `failure`, `dtype`, `shape`, `seam`, `execution`, as `train` names
  them.
- `allocation` (private), for the host copies of `host_copy.hpp`.
- `device_kernels` (private), for the kernels of `assignment_kernels.hpp`.

## Public entry points

| Header | Declares |
| --- | --- |
| `<SushiAI/vision/training/head_delta_loss.hpp>` | `emit_head_delta_loss` |
| `<SushiAI/vision/training/distribution_expectation_graph.hpp>` | `emit_distribution_expectation` |
| `<SushiAI/vision/training/distribution_focal_loss.hpp>` | `emit_distribution_focal_loss` |
| `<SushiAI/vision/training/anchor_bias_init.hpp>` | `AnchorBiasHead`, `derive_anchor_bias_heads`, `initialize_anchor_biases`, which `*` patterns narrow to some biases |
| `<SushiAI/vision/training/free_assignment_stage.hpp>` | `FreeLeafKind`, `FreeLeaf`, `FreeLevelViews`, `FreeAssignmentStage` |
| `<SushiAI/vision/training/free_batch_decoder.hpp>` | `FreeLevelLogits`, `FreeBatchDecoder` |
| `<SushiAI/vision/training/free_detection_loss.hpp>` | `FreeLossValues`, `FreeLossTermIDs`, `emit_free_detection_loss` |
| `<SushiAI/vision/training/free_class_loss.hpp>` | `FreeClassLoss` |
| `<SushiAI/vision/training/free_class_loss_choice.hpp>` | `K_FREE_CLASS_LOSS_KEY`, `make_assigned_class_loss`, `read_free_class_loss` |
| `<SushiAI/vision/training/free_loss_terms.hpp>` | `FreeLossTerms` |
| `<SushiAI/vision/training/free_loss_gains.hpp>` | `FreeLossGains`, `K_FREE_LOSS_GAIN_KEYS`, `validate_free_loss_gains`, `read_free_loss_gains` |
| `<SushiAI/vision/training/free_objective.hpp>` | `K_FREE_OBJECTIVE_TYPE`, `K_FREE_PROJECTION_ROLE`, `K_FREE_BOX_VALUE`, `K_FREE_CLASSES_VALUE`, `K_FREE_DISTRIBUTION_VALUE`, `K_FREE_L1_VALUE`, `FreeObjective`, `add_free_loss_metrics` |
| `<SushiAI/vision/training/free_objective_factory.hpp>` | `build_free_objective`, `make_free_objective` |
| `<SushiAI/vision/training/host_assignment.hpp>` | `HostValue`, `HostAssignment` |
| `<SushiAI/vision/training/step_losses.hpp>` | `StepTerm`, `StepLosses` |
| `<SushiAI/vision/training/two_pass_detection_step.hpp>` | `TwoPassDetectionStep` |
| `<SushiAI/vision/training/target_assignment.hpp>` | `TargetAssignment` |
| `<SushiAI/vision/training/free_device_assignment.hpp>` | `FreeDeviceAssignment` |
| `<SushiAI/vision/training/free_host_assignment.hpp>` | `FreeHostAssignment` |
| `<SushiAI/vision/training/box_overlap_graph.hpp>` | `BoxCorners`, `BoxOverlap`, `split_box_corners`, `emit_box_overlap` |
| `<SushiAI/vision/training/yolox_model_facts.hpp>` | `YoloxLevelPorts`, `YoloxModelFacts`, `derive_yolox_model_facts` |
| `<SushiAI/vision/training/yolox_loss_settings.hpp>` | `YoloxLossSettings`, `K_YOLOX_LOSS_KEYS`, `validate_yolox_loss_settings`, `read_yolox_loss_settings` |
| `<SushiAI/vision/training/yolox_loss_terms.hpp>` | `YoloxLossTerms` |
| `<SushiAI/vision/training/yolox_detection_loss.hpp>` | `YoloxLevelLossValues`, `YoloxLossValues`, `YoloxLossTermIDs`, `emit_yolox_detection_loss` |
| `<SushiAI/vision/training/yolox_objective.hpp>` | `K_YOLOX_OBJECTIVE_TYPE`, `K_YOLOX_GRADIENT_REDUCTION`, the `K_YOLOX_*` role and value names, `YoloxLeafKind`, `YoloxLeaf`, `YoloxObjective`, `yolox_loss_terms` |
| `<SushiAI/vision/training/yolox_objective_factory.hpp>` | `build_yolox_objective`, `make_yolox_objective` |
| `<SushiAI/vision/training/yolox_host_assignment.hpp>` | `YoloxHostAssignment` |
| `<SushiAI/vision/training/free_model_facts.hpp>` | `FreeLevelPorts`, `FreeLevelFacts`, `FreeModelFacts`, `derive_free_model_facts` |
| `<SushiAI/vision/training/free_bias_init.hpp>` | `free_class_bias`, `initialize_free_biases`, which `*` patterns narrow to some biases |
| `<SushiAI/vision/training/anchor_head.hpp>` | `AnchorHead` |
| `<SushiAI/vision/training/multi_scale_section.hpp>` | `K_MULTI_SCALE_SECTION`, `TrainingSize`, `MultiScaleSchedule`, `read_multi_scale_section`, `draw_size_index`, `count_batches_per_size` |
| `<SushiAI/vision/training/head_delta_rule.hpp>` | `HeadDeltaBatch`, `HeadDeltaRule` |
| `<SushiAI/vision/training/head_delta_rule_choice.hpp>` | `choose_head_delta_rule` |
| `<SushiAI/vision/training/best_shape_head_delta_rule.hpp>` | `BestShapeHeadDeltaRule` |
| `<SushiAI/vision/training/shape_ratio_head_delta_rule.hpp>` | `ShapeRatioHeadDeltaRule` |
| `<SushiAI/vision/training/anchor_objective.hpp>` | `AnchorHead`, `AnchorObjective` |
| `<SushiAI/vision/training/anchor_objective_factory.hpp>` | `build_anchor_objective`, `make_anchor_objective` |
| `<SushiAI/vision/training/anchor_training_step.hpp>` | `AnchorTrainingStep` |
| `<SushiAI/vision/training/detection_step.hpp>` | `DetectionStep`, the update, counters and input both detection steps answer for |
| `<SushiAI/vision/training/truth_from_roles.hpp>` | `K_TRUTH_BOX_VALUES`, `describe_truth_roles`, `HostRole`, `truth_from_host_roles`, `truth_from_roles` |
| `<SushiAI/vision/training/detection_truth_check.hpp>` | `check_truth_layout`, `check_truth_weights`, `check_truth_labels`, `check_truth_finite` |
| `<SushiAI/vision/training/detection_run_check.hpp>` | `DetectionRunSubject`, `DetectionRunPlan`, `check_detection_run` |
| `<SushiAI/vision/training/pixel_extents.hpp>` | `PixelExtents` |
| `<SushiAI/vision/training/pixel_labels.hpp>` | `validate_pixel_label_values`, `validate_pixel_labels` |
| `<SushiAI/vision/training/pixel_targets.hpp>` | `fill_pixel_targets` |
| `<SushiAI/vision/training/dice_targets.hpp>` | `DiceLeaves`, `fill_dice_targets` |
| `<SushiAI/vision/training/pixel_losses.hpp>` | `K_DICE_EPSILON`, `emit_pixel_cross_entropy`, `DiceOperands`, `emit_soft_dice`, `TverskyWeights`, `emit_focal_tversky` |
| `<SushiAI/vision/training/segmentation_metrics.hpp>` | `K_MEAN_IOU_METRIC`, `K_PIXEL_ACCURACY_METRIC`, `K_PIXEL_CLASSES_VALUE`, `measure_segmentation` |
| `<SushiAI/vision/training/pixel_cross_entropy_objective.hpp>` | `K_PIXEL_CROSS_ENTROPY_TYPE`, `K_PIXEL_TARGETS_LEAF`, `K_PIXEL_WEIGHTS_LEAF`, `PixelCrossEntropyObjective`, `make_pixel_cross_entropy_objective` |
| `<SushiAI/vision/training/dice_objective.hpp>` | `K_DICE_TYPE`, the five `K_DICE_*_LEAF` names, `DiceObjective`, `make_dice_objective` |
| `<SushiAI/vision/training/focal_tversky_objective.hpp>` | `K_FOCAL_TVERSKY_TYPE`, `FocalTverskyObjective`, `make_focal_tversky_objective` |


`FreeObjective`, objective type `anchor_free`, trains the one-to-many ports of an anchor-free
head, and its one-to-one ports when the model publishes that copy. Its section holds the four gains
and `one_to_many_weight_start` (0.8) and `one_to_many_weight_end` (0.1); strides, ports, `reg_max`
and classes come from the traced model. With a one-to-one copy the loss is the one-to-many loss
times its weight plus the one-to-one loss times the rest of 1. The weight falls in a straight line
from the start at epoch 0 to the end at the run's last epoch (`one_to_many_weight`), and the two
weights are leaves the step writes, so the step compiles once. Each copy has its own
`FreeAssignmentStage`: the one-to-one stage reads the task's `one_to_one` assigner and names its
leaves `free.one_to_one.<kind>`. `TwoPassDetectionStep` splits the step at the ports and hands
their tensors to a `TargetAssignment`, which writes the loss leaves and the bin values; then the
loss graph, its backward and the optimiser run. `sushiai train` passes `FreeDeviceAssignment`,
whose kernels read the ports and write the leaves where they are
([How the kernels assign](#how-the-kernels-assign)). `FreeHostAssignment` runs
`FreeAssignmentStage` on the host and is the reference its test compares with. The graph keeps the
four terms: `FreeObjective`
declares them as metric values (`free.box`, `free.classes`, `free.distribution`, `free.l1`; the last
two only when `reg_max` and `l1_gain` leave them on), each before its gain and, with a one-to-one
copy, mixed by the same two weights as the total, and the step returns them and the loss as
`StepLosses`, which `free_loss_terms` names. `loss` keeps each term in the `Train::LossTrace` it returns, under the name
it is published by and, for the one-to-one copy, under that name with `.one_to_one` and beside the
two weight leaves, and `declare_metric_values` reads them from the trace it is handed, so the
objective holds no state between the two calls; an evaluation graph passes an empty trace and
gets no term. The double oracle of the loss, `evaluate_free_detection_loss`, is a test helper in
`tests/support/free_detection_loss_host.hpp`. A run matches the dataset against
`TwoPassDetectionStep::input_description()` with `Train::match_input` before its first batch, and a
fresh run, without weights or with `fresh_weights`, starts the head's last biases. The stage and `FreeBatchDecoder`
return `InvalidDescription` on a NaN or an infinity in a port value or a valid truth box, naming the
level and index.

### How the kernels assign

`FreeDeviceAssignment` records the kernels of `<SushiAI/device_kernels/assignment_kernels.hpp>`
once and replays the recording for each batch. The recording has a fixed number of box slots an
image, 64 at first; a truth with more boxes doubles them until it fits and records again. An empty
slot has the label `K_NO_BOX`, and every kernel leaves it at once.

| Order | Kernel | Work-items | What it writes |
| --- | --- | --- | --- |
| 1 | `record_prediction_decode`, per level | one per anchor | the box in pixels, and the index of the first value that is not finite |
| 2 | `record_candidate_lists`, per level | one per box slot and slice of 128 anchors | the best `topk` anchors of the slice |
| 3 | `record_candidate_picks` | one per box slot | the best `topk` of its lists, entered in the rows of their anchors |
| 4 | `record_contest_settling` | one per anchor | the one owner of the anchor |
| 5 | `record_owner_metrics`, per level | one per anchor | the metric, and the largest metric and overlap of the owner |
| 6 | `record_target_scores`, a sum, `record_score_divisor` | one per anchor | the soft class target and the divisor of the loss |
| 7 | the leaf kernels, per level | one per anchor, value or side | the leaves the loss reads |

Steps 2 to 4 run again with `topk2` over the owned anchors when it differs from `topk`, as in the
one-to-one copy. A list orders its anchors by metric and then by index, the order of
`select_top_k`, and an anchor outside the region of its box takes a place with a metric of 0, so
the kernels pick the anchors `TaskAlignedAssigner` picks. The boxes and overlaps are float32 where
the host sums the bins in float64.

The anchor points and the safe boxes are written when the assignment is bound, since no batch
changes them. The bin values and the two branch weights are written again after
`set_one_to_many_weight`.

The class term of each level comes from a `FreeClassLoss`, which the section's `class_loss`
chooses; `emit_free_detection_loss` divides the sum of every level's terms by `target_scores_sum`
whichever it is. `FreeClassLoss::emit_sum` weighs and adds what `emit` returns; `bce` overrides it
with `LOGISTIC_LOSS`, one node for the terms, the weights and the sum.

The box and the distribution terms of a level are one node too, `FREE_BOX_LOSS`, which decodes the
port itself. The distances and the safe boxes are read only by a loss that weighs quality and, the
distances alone, by the L1 term.

| `class_loss.type` | Positive anchor | Negative anchor | Keys (default) |
| --- | --- | --- | --- |
| `bce` (or no `class_loss`) | cross entropy against the task-aligned score | cross entropy against 0 | none |
| `varifocal` | `q` times the cross entropy against `q` | `alpha p^gamma` times the cross entropy against 0 | `alpha` (0.75), `gamma` (2) |
| `mal` | cross entropy against `q^gamma` | `p^gamma` times the cross entropy against 0, no gradient through `p^gamma` | `gamma` (1.5) |

`p` is the sigmoid of the logit and `q` the IoU of the anchor's decoded box with its target box,
with no gradient through it. A positive whose box does not overlap keeps `q` at 1e-7, so it stays a
positive. `varifocal` uses the terms of `Train::make_varifocal_terms`; `mal` is DEIM's
matchability-aware loss. Both branches of a model with a one-to-one copy use the same loss.

`"sample_weight": true` in any of the three detection sections scales each image's terms by the `[B]`
float32 role `sample_weight`, and the objective then declares that role, so data publishing it
under a section without the key is refused. `truth_from_roles` copies it into
`GroundTruthBatch::weights`. An anchor objective multiplies the image's part of every delta and
of the cost; an anchor-free one multiplies the image's class cross entropy, box and distribution
weights and L1 scale. No normaliser counts the weights: `target_scores_sum` and the assignment
counts stay as they were, so a batch of weights 0.5 has half the loss of a batch of weights 1.

`AnchorObjective` computes each batch's deltas and cost through a `HeadDeltaRule` chosen once from
the task's `assignment`: `best_shape` gives `BestShapeHeadDeltaRule`, which runs `compute_head_delta`
and `measure_head_cost` as before, and `shape_ratio` gives `ShapeRatioHeadDeltaRule`, which assigns
every level with `ShapeRatioAssignment` and takes the deltas and the loss, which is the cost, from
`compute_shape_ratio_delta`. The shape-ratio rule takes logit heads whose `size` is
`squared_sigmoid` and refuses others; the Darknet rule takes `exponential` sizes only.
## The delta loss

`emit_head_delta_loss(builder, head, delta, scale)` emits `-scale * sum(delta * head)` as `MUL`,
`RESHAPE`, `SUM_ROWS` and `SCALE`. `delta` is an input leaf, so the gradient at `head` is
`-scale * delta` and the value of the root means nothing. It returns a `Graph::Traced`: a `head`
and a `delta` of different shapes or element types are refused by `MUL` as
`InvalidDescription`, and nothing is emitted.

`emit_distribution_expectation`, `emit_distribution_focal_loss`, `emit_pixel_cross_entropy` and
`emit_soft_dice` also return a `Graph::Traced`, and `emit_free_detection_loss` a
`Result<FreeLossTermIDs>`. Each still stops the process on operands that break its stated
shapes; the failure they return is one the builder refused.

## The anchor objective

`AnchorObjective::make(network, layout, heads)` takes one `AnchorHead` per head of the layout, in
the layout's order: the name the model publishes the head under, its `HeadShape`, its
`HeadOptions` and its `HeadTrainingOptions`. The shape is part of the description because
`Train::Objective::declare` runs before the model is traced, when no head has a shape yet. Every
head carries the same batch.

- `declare` adds one float32 leaf per head, shaped `[B, H, W, A * (5 + C)]`, under the role
  `delta.<output name>`.
- `loss` adds `emit_head_delta_loss` over the heads with `scale = 1 / batch`. It returns an
  `InvalidDescription` status when the model does not publish a head, and when the builder's
  `MUL` refuses a head of another shape.
- `measure_cost(deltas)` returns the `HeadCost` of every head summed field by field.
- It keeps the default `feed`, which reports that the objective is fed by its own step, and it
  reports no metric through `measure`; `measure_cost` reports the cost of its heads instead.

## The YOLOX objective

`YoloxObjective`, objective type `yolox`, trains the class, box and objectness ports of a YOLOX
head. Its section holds `box_gain` (5.0), `l1_epochs` (15) and `sample_weight`; strides, ports and
classes come from the traced model, and the assigner settings from the model file's task section.
`YoloxHostAssignment` decodes the ports, matches the truth with `Detect::Yolox::SimOTAAssigner`
and writes each level's targets, the foreground count and the L1 switch. The loss, stated in
[`TRAINING_RULES.md`](../../../docs/design/VISION/TRAINING_RULES.md), is `box_gain` times the sum of `1 - IoU^2` over the matched cells, the objectness cross
entropy over every cell, the class cross entropy over the matched cells against one-hot times IoU,
and in the last `l1_epochs` epochs the L1 of the raw boxes, each divided by the foreground count
of the batch. `emit_yolox_detection_loss` multiplies the L1 term by the switch leaf, so the step
compiles once. The gradients of the batches of one update are averaged
(`K_YOLOX_GRADIENT_REDUCTION`), since each batch's loss is already a mean. The metric values are
`yolox.box`, `yolox.objectness`, `yolox.classes` and, with L1 epochs, `yolox.l1`, each before its
gain; `yolox_loss_terms` names them from `StepLosses`.

## The training step

`AnchorTrainingStep` owns one `Train::TrainingStep` over the graph of `build_training_graph`,
compiled around a `Train::HostStage` that reads every head and writes every delta leaf. The
step therefore has two parts: the nodes up to the last head, and the rest. The caller builds
the graph, binds its pool with `Train::bind_parameters`, makes the optimizer, and passes the
parts to `make`.

`run(inputs, truth)` does four things in order:

1. It checks the feed and the truth. A truth of another batch or array size is `Incompatible`; a
   valid row whose label names no class of a head is `InvalidDescription`.
2. It copies the inputs into the training graph and runs the first part, so the heads come out
   under batch statistics.
3. It calls `compute_head_delta` on each head and copies the delta into that head's leaf.
4. It runs the second part: the backward pass, the optimizer's update and the
   running-statistic blend, once.

The forward pass runs once a step, and the deltas come from the heads the backward pass
differentiates.

It returns `measure_cost` of the deltas it fed. `deltas()` returns them, and `output(name)`
gives the tensor of any output the model published, the heads among them.

The host stage copies the heads to the host and its leaves back with `read_elements` and
`write_elements`, so both must be float32, as the loss and the logits `Train::Trainer` reads are.

## The truth from roles

A detection dataset publishes four roles (`docs/design/DATASETS/README.md`) and the truth reads three of them: `boxes` `[N, M, 4]`
float32 as x1, y1, x2, y2 in pixels of the input, `classes` `[N, M]` int32, and `valid`
`[N, M]` float32. `AnchorTrainingStep::run` reads a `Detect::GroundTruthBatch`, which holds the
same rows as int64 labels and byte flags. `truth_from_roles.hpp` joins the two.

`describe_truth_roles(max_objects, classes)` returns the three `Data::TargetDescription`s in the
form `Train::match_roles` takes, so a program can refuse a dataset before the first batch. A
class count of 0 accepts a dataset of any count; the model's class count refuses one that
differs. An `M` below 1 and a negative class count are `InvalidDescription`.

`truth_from_roles(batch, truth)` finds the roles by name, in whatever order the batch holds
them, copies the corners, widens each class to int64 and writes each flag as a byte. The
caller owns `truth` and passes the same object for every batch: its arrays are assigned in
place, so after the first batch of a size the copy allocates nothing. The box units are left as
they are, because both sides use pixel corners. `truth_from_host_roles(roles, truth)` does the
copy over `HostRole` views (name, extents, element type, first value), which
`truth_from_roles` builds from the tensors of the batch; a caller that holds the values in
host memory calls it without a device.

| Refusal | Code |
| --- | --- |
| The batch lacks one of the three roles; the message lists the roles it carries | `InvalidDescription` |
| A flag that is neither 0 nor 1, a NaN included; the message names the image and the slot | `InvalidDescription` |
| A role of another rank or element type | `Incompatible` |
| A `boxes` whose last axis is not 4, or `classes` or `valid` with other `[N, M]` than `boxes` | `Incompatible` |
| A tensor with no storage or with strides that are not its layout's | `Incompatible` |

A failure leaves `truth` as it was. The function does not check a label against a class count
or a box against the image; `AnchorTrainingStep::run` and `validate_head_truth` do.

## Tests

| File | Covers |
| --- | --- |
| `tests/vision/training/test_head_delta_loss.cpp` | The four nodes, the root under autograd, the refusals |
| `tests/vision/training/test_anchor_objective.cpp` | The leaves, the summed root, the summed cost, the refusals |
| `tests/vision/training/test_anchor_objective_factory.cpp` | The heads from the published shapes, the options from the section, the refusals |
| `tests/vision/training/test_truth_from_roles.cpp` | The three descriptions, the copy with a tolerance of zero, the storage kept between batches, the refusals |
| `tests/vision/training/test_detection_truth_check.cpp` | The batch, row count and array sizes of a truth, a label outside the classes by row and holder, a padding row left unchecked |
| `tests/vision/training/test_detection_run_check.cpp` | The epochs, the first batch, the batch size and the roles of a run. Reads no batch |
| `tests/vision/training/test_pixel_targets.cpp` | The label check, the indices and weights of the cross entropy, the four Dice leaves, a mask with no kept pixel, the refusals and that a refused fill writes nothing. Needs an engine |
| `tests/vision/training/test_pixel_cross_entropy_objective.cpp`, `test_dice_objective.cpp`, `test_pixel_extents.cpp` | What `make` keeps and refuses, that 54 and 55 images of 512 by 512 over 150 classes are both accepted, the leaves, the nodes of both losses, both factories and what they refuse |
| `tests/vision/training/test_segmentation_metrics.cpp` | Mean IoU and pixel accuracy of one step from its class value by hand, 4100 classes, and the steps refused. Needs an engine |
| `tests/vision/training/test_pixel_cross_entropy_objective.cpp` (root) | Both losses and their gradients at the logits against the host, a mask of ignored pixels alone, a label out of bounds |
| `tests/vision/training/test_pixel_cross_entropy_objective.cpp` (root) | Two convolutions and a `SegmentHead` fitting one batch through `Train::Trainer` |
| `tests/vision/training/test_head_delta_loss.cpp` (root) | The gradient at the head on an engine |
| `tests/vision/training/test_anchor_training_step.cpp` (root) | The leaves fed, a bias after one step, a running mean blended once, the run count restored, an accumulated update against one over the whole batch, the refusals |

## The objective from the files

`build_anchor_objective(given, attributes)` builds an `AnchorObjective` from what a run's files
state. It reads three things of the `Train::ObjectiveContext`:

| From | Through | Gives |
| --- | --- | --- |
| `given.task` | `Detect::Anchor::read_anchor_task` | The layout, and each head's output name and decode options |
| `attributes` | `Detect::Anchor::read_head_training_section` | One `HeadTrainingOptions`, given to every head |
| `given.input_sample`, `[H, W, C]` | | The `NetworkSize` |
| `given.outputs` | `Train::find_output_shape` | Each head's `HeadShape`, from `[batch, H, W, A * (5 + C)]` |

It refuses a model with no task, a head the model does not publish, an output whose batch or
channels differ from what the task implies, and data whose class count is not the task's. A
class count of 0 in the context is data that states none and is accepted.
`make_anchor_objective` is the same function in the shape of a `Train::ObjectiveFactory`; it is
the `anchor` row `Vision::register_objectives` adds.

The head shapes come from `Train::list_output_shapes` over the probe graph, which
`AnchorTrainingStep` needs anyway and which is traced with no engine.

## How a detection run drives a step

The module holds no epoch loop. `sushiai train` drives both steps through the loop every run
takes (`applications/programs`, `run_detection`): it reads a batch, copies its roles into a
`GroundTruthBatch` with `truth_from_roles`, calls `AnchorTrainingStep::run` or
`TwoPassDetectionStep::run`, and applies the schedule, the checkpoints and the validation around
them. The steps add the `copy.input`, `device.run`, `host.readback`, `host.assign` and
`host.loss` profile zones; `FreeAssignmentStage::assign`, `YoloxHostAssignment::assign` and
`FreeDeviceAssignment::assign` are `host.assign`. The last of them holds the copy of the truth, the
wait for its kernels and the read of what they found, and copies no port, so a step over it has no
`host.readback`.
The module names `profile` privately.

`make` takes the batches one update reads. At 1 every `run` updates; above 1 the step compiles
the update as a plan of its own (`Train::make_batch_step`), each `run` adds the gradients of its
batch, and `apply_update()` applies them. How the batches combine follows the loss: the
Darknet delta of `best_shape` averages over images, so their mean is taken, while `shape_ratio`
and the anchor-free loss scale with the batch, so their sum is taken, as the reference recipes
accumulate. `run_count()` counts the batches run, and `restore_run_count(count)` sets the count
of every plan, which a resumed run needs for a model with dropout.

## What the two detection engines share

The anchor and the anchor-free engine differ in the cost they report and in how a step turns
outputs into leaves. Two checks do not differ, and each lives in one file that both use.

- `check_truth_layout` and `check_truth_labels` are the truth checks of `AnchorTrainingStep::run`
  and of both host assignments, which also call `check_truth_finite`. The caller passes the batch it was built for, the words that say
  what fixed it, and for the labels the class count and the name of what holds it: a head's
  output for the anchor step, "the model" for the two-pass step.
- `check_detection_run` is the check of every detection run before its first update. A
  `DetectionRunSubject` carries the batch and class count of the model and the words of the
  messages; a `DetectionRunPlan` carries the epochs and the start.

## The per-pixel objectives

Both objectives read one NHWC `[N, H, W, C]` output, the logits, and the role `mask`, `[N, H, W]`
int32, in which a pixel holds a class in `[0, C)` or the ignore index. `R` below is `N * H * W`.
The logits are viewed as `[R, C]` rows by a `RESHAPE`; no value is copied. The loss and the
`pixel_classes` metric value read the same rows: `loss` emits the `RESHAPE` once and keeps it in
its `Train::LossTrace` under `pixel.rows`, and `declare_metric_values` reads it from the trace it
is handed, so a training graph carries one. An evaluation graph has no loss and passes an empty
trace, so the hook emits the rows itself. Both are made with a
`PixelExtents`, an ignore index, 255 by default, and the element type of their real leaves,
which must be the type of the logits. An ignore index inside `[0, C)` is refused.

`feed` checks every label with `validate_pixel_labels` before it writes a leaf, so a batch
with a label at or above `C` that is not the ignore index stops the step as `Incompatible`
with the pixel named, and the leaves keep the last batch. The check matters beyond the
message: a label outside `[0, C)` that is not the ignore index would be read as an ignored pixel
and lose its loss without a word.

Both objectives publish the class of each pixel through `declare_metric_values`: the
`[R, C]` rows go through `argmax_rows`, which writes an int64 `[R]` value, the lowest class on a
tie, and the step keeps it under `pixel_classes` (`K_PIXEL_CLASSES_VALUE`). `measure` appends
`mean_iou` and `pixel_accuracy` through `measure_segmentation`, which adds the value and the mask
to a `Segment::ConfusionMatrix` built for the step; no logit is read on the host. The device
computes the argmax in the replay of every step, so `R * C` reads happen there whether or not
`TrainerOptions::track_metrics` is set. The numbers are those of the training batch under batch
statistics, not of a validation pass. The matrix is `C * C` int64 counts, so a model of 4100
classes holds 134 MB for the metrics; `make` refuses only a count whose matrix no host can
address, naming it. A class value outside `[0, C)` at a counted pixel stops `measure` as
`Incompatible` with the pixel named.

### pixel_cross_entropy

The loss is the mean, over the pixels that are not ignored, of minus the log-probability of
each pixel's class:

```
log_p   = LOG_SOFTMAX(logits as [R, C])
picked  = TAKE_ALONG(log_p, targets)                        [R]
loss    = -SUM_ROWS(picked as [R, 1] * weights)            [1]
```

| Leaf | Shape | `fill_pixel_targets` writes |
| --- | --- | --- |
| `targets` | int32 `[R]` | `mask[r]`, the ignore index included |
| `weights` | real `[R, 1]` | `1 / kept` for a kept pixel, 0 for an ignored one |

The one weight leaf carries both the masking and the divisor. An ignored pixel keeps the ignore
index in `targets`, which lies outside `[0, C)`, so `TAKE_ALONG` reads it as zero and
`PUT_ALONG` writes nothing for it in the gradient; the zero weight is still needed, since it also
carries the divisor. With the divisor in the leaf the graph needs no scalar
leaf and no `DYNAMIC_SCALE`. Beside the next-token form, the cost is one `[R, 1]` real leaf,
4 bytes a pixel in float32, and one `[R, 1]` `MUL`. `1 / kept` is rounded once to the leaf's
type, a relative error of about 6e-8 in float32. A mask with no kept pixel gives a loss of 0
and a gradient of zeros.

`TAKE_ALONG` indexes a column of one row, so no product `R * C` is an index and `make` refuses no
size of the batch: 55 images of 512 by 512 over 150 classes, 2 162 688 000 scores, build. The
refusal of `N * H * W * C` above 2 147 483 647 went with the table of `R * C` single rows.

### dice

The loss is one minus the soft Dice score of the softmax probabilities, averaged over the
classes present, a class being present when a kept pixel holds it:

```
p       = softmax(logits as [R, C])
picked  = TAKE_ALONG(p, labels)                              [R]
I[c]    = SCATTER_ADD_ROWS(picked as [R, 1], labels)[c]      p of class c over its own kept pixels
P[c]    = MATMUL(kept transposed, p)[c]                      p of class c over every kept pixel
loss    = SUM_ROWS(class_weights * (1 - 2 I / (P + class_pixels + 1e-6)))
```

| Leaf | Shape | `fill_dice_targets` writes |
| --- | --- | --- |
| `labels` | int32 `[R]` | `mask[r]`, the ignore index included |
| `kept` | real `[R, 1]` | 1 for a kept pixel, 0 for an ignored one |
| `class_pixels` | real `[C]` | The kept pixels of each class |
| `class_weights` | real `[C]` | `1 / present` for a present class, 0 for an absent one |

The 1e-6 in the denominator is `K_DICE_EPSILON`. It keeps the ratio of an absent class, whose
weight is 0, from being 0 over 0. The loss has no smoothing term in the numerator. A mask with
no kept pixel gives a loss of 0.

Dice is its own objective and not a term of `pixel_cross_entropy`: each of the two has its own
leaves and its own fill. A file trains on both through the `sum` objective of `layers/train`,
which adds the losses of its terms with stated weights and reports `mean_iou` and
`pixel_accuracy` once, from its first term: both objectives state those two names through
`metric_names()`, so the sum measures the second term not at all (B-76).

An ignored pixel keeps the ignore index in `labels`, outside `[0, C)`: `TAKE_ALONG` reads its
probability as zero and `SCATTER_ADD_ROWS` skips its row, so it adds to no class and takes no
gradient. `kept` is read once, by the `MATMUL` that sums the probabilities of each class over the
kept pixels. The one `labels` leaf replaces the two index leaves the form with a gathered table
needed, and the same leaf is the cross entropy's `targets`.

No leaf holds `R * C` elements. For one 512 by 512 image over 150 classes in float32, `R` is
262 144: `labels` and `kept` are 1 048 576 bytes each and the two class leaves 600 bytes each, so
`feed` writes 2 098 352 bytes a step. The gradient crosses the scatter-add through the
`K_SCATTER_ADD_ROWS` rule of `core/autograd`, a row gather by `labels`, and the take through
`K_PUT_ALONG`.

The class sums are `SCATTER_ADD_ROWS` of the picked probabilities, whose lowering walks the `R`
pixels in one work-item because it has one right-hand column. `SUM_ALONG` of `PUT_ALONG` is the
other form `docs/design/GRAPH_CAPABILITIES/GRAPH.md` (G6) names, parallel over `R * C` elements
at the cost of an `[R, C]` device value. Neither was timed: no build has run since the two forms
exist, so the scatter-add stays and the choice is open until a run measures both.

### focal_tversky

The Tversky index weighs the two kinds of error apart, and the exponent raises the weight of the
classes the model still misses (Abraham and Khan, 2019):

```
TI[c]   = I[c] / (I + alpha (P - I) + beta (class_pixels - I) + 1e-6 / 2)
loss    = SUM_ROWS(class_weights * max(1 - TI, 1e-7) ^ (1 / gamma))
```

| Key | Symbol | Default |
| --- | --- | --- |
| `false_positive_weight` | alpha | 0.3 |
| `false_negative_weight` | beta | 0.7 |
| `gamma` | gamma | 4/3 |
| `ignore_index` | | 255 |

`I`, `P`, the leaves and their fill are those of `dice`; the objective declares the same four leaves
through the same code. At `alpha = beta = 0.5` and `gamma = 1` the loss equals `dice`: the miss is
then left without the clamp and the power. Both weights 0, or a gamma of at most 0, are refused.
