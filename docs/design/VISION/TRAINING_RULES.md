# Training rules

Detail page for [VISION](README.md) phase 11. It states the matching and the loss that
`detect/anchor` runs for YOLOv5 and the YOLOX units, for an author who writes them anew.

## Why these units are written anew

`shape_ratio_assignment.cpp` and `shape_ratio_delta.cpp` hold the training rule of YOLOv5, whose
code is licensed under the AGPL-3.0. `simota_assigner.cpp`, `yolox_anchors.cpp`, `yolox_decode.cpp`,
`yolox_target_leaves.cpp` and `yolox_detection_loss.cpp` were adapted from YOLOX 0.3.0, under the
Apache License 2.0, as `NOTICE.md` says. The licence of YOLOX permits that; SushiAI still writes its
own.

The author reads this page, the papers it names, the headers and the tests of the units, and every
other unit of the module. The author does not open Ultralytics, YOLOX, the seven `.cpp` files, the
pages beside them, `modules/vision/detect/README.md` or the git history of those files. The public
interfaces stay as their headers declare them.

## YOLOv5: matching by the ratio of sides

No paper states this rule. This section states it in full and is its authority in SushiAI.

**Match.** A truth of width `w` and height `h` fits an anchor of `a_w` by `a_h` when

```
max(w / a_w, a_w / w, h / a_h, a_h / h) < ratio_limit
```

Each anchor of the head's mask is tested on its own, so a truth may fit several, and several heads.
A truth without area fits none.

**Cells.** With the truth's centre `(g_x, g_y)` in cells, the truth takes the cell that holds it.
On each axis it also takes one neighbour: with `f` the fraction of the coordinate, the lower
neighbour when `f < neighbour_offset`, the upper one when `f > 1 - neighbour_offset`, and none
outside the grid. At the default offset of 0.5 a truth takes three cells, or fewer at a border or on
the middle of a cell.

**One slot, one truth.** Where two truths ask for one anchor of one cell, the truth of the larger
shape IoU with the anchor keeps it: the IoU of the two boxes when their centres coincide. The lower
truth row wins a tie. The records leave in the order `AssignmentRule::assign` states.

## YOLOv5: the loss of one head

The head codes a box with squared sigmoids: the centre is `2 sigmoid(t) - 0.5` cells from the corner
of its cell, and a side is `(2 sigmoid(t))^2` times the anchor's. `head_decode` holds this decoding
and the loss calls it.

Three means are taken over one head:

| Term | Mean over | Value |
| --- | --- | --- |
| Box | The assigned slots | `1 - CIoU` of the decoded box and the truth |
| Objectness | Every slot of the head | Binary cross entropy against the slot's target |
| Class | The assigned slots times the classes | Binary cross entropy against the one-hot class; 0 for one class |

CIoU is the complete IoU of Zheng et al. (2020), which `iou` and `iou_gradient` compute. The
trade-off of its aspect term is a constant under the derivative (`BoxGradient::FixedTradeOff`). The objectness target of an assigned slot is its CIoU, or 0 when that
is negative, and 0 on every other slot. The target is a number: no gradient passes through it.

The level's loss is the batch size times `box * F_box + objectness * F_obj + class * F_cls`, with
`L` heads, `C` classes and an input of `h` by `w` pixels:

| Factor | Value | Purpose |
| --- | --- | --- |
| `F_box` | `box_gain * 3 / L` | The base gains are for three heads |
| `F_cls` | `class_gain * (C / 80) * 3 / L` | and for 80 classes |
| `F_obj` | `objectness_gain * (w h / 640^2) * 3 / L * balance` | and for an input of 640 by 640 |

The balance is 4, 1, 0.4 from the finest of three heads, and 4, 1, 0.25, 0.06, 0.02 by position for
any other count. Those numbers and the base gains are the settings the published models were trained
with.

An image weight multiplies every term of its image; the counts the means divide by do not change.
The delta is minus the batch size `B` times the derivative of the loss by each logit. The loss holds a
factor `B` of its own, so by the chain rule every delta holds `B^2`:

- A box logit has `B^2 F_box / n` times the gradient of CIoU at the decoded box, times the derivative
  of the decoding, where `n` is the number of assigned slots. A value that is not finite, which a
  decoded side of 0 gives, is written as 0.
- An objectness logit has `B^2 F_obj / slots * (target - sigmoid(t))`.
- A class logit has `B^2 F_cls / (n C) * (one-hot - sigmoid(t))`.

The oracle is the central difference of `measure_shape_ratio_loss` with the targets held fixed. The
order in which the terms are summed is the author's.

## YOLOX: cells and decoding

YOLOX predicts one box per cell: two offsets from the cell's top left corner, and the logarithms of
the width and the height, in cells (Ge et al., 2021, "Anchor-free"). For the cell `(g_x, g_y)` of
stride `s`:

```
centre = ((g_x + p_x) s, (g_y + p_y) s)      size = (exp(p_w) s, exp(p_h) s)
score of class c = sigmoid(objectness) sigmoid(class logit c)
```

`build_yolox_anchors` lists the cells level by level, each level row by row, with the centre
`((g_x + 0.5) s, (g_y + 0.5) s)`. The decoder writes its boxes in that order. The head's outputs are
NHWC, so a level is one pass over the rows of its grid.

## YOLOX: SimOTA

Per image, with the valid truths `G` and the cells `A`:

1. **Candidates.** A cell is a candidate when its centre lies strictly inside some truth's box, or
   strictly inside the square of half side `center_radius * s` around some truth's centre. Against one
   truth, a candidate is central when both hold for that truth.
2. **Cost.** For a candidate `j` and a truth `i`,
   `c_ij = L_cls + iou_weight * -log(IoU_ij + 1e-8)`, the pairwise cost of the paper's equation 1.
   `L_cls` is the binary cross entropy summed over the classes between the truth's one-hot class and
   `sqrt(sigmoid(objectness) * sigmoid(class))`, each logarithm held at -100 or above. The cost is
   computed in `double`.
3. **How many.** The truth takes `k_i` candidates, the dynamic `k` of OTA (Ge et al., 2021): the sum
   of its `candidate_topk` largest IoUs over the candidates, rounded down, and at least 1.
4. **Which.** The `k_i` cheapest, where every central candidate comes before every other. The order is
   the pair (not central, cost), so no large number is added to a cost. A tie goes to the lower cell.
5. **Contested cells.** A cell taken by several truths stays with the first by the same pair; a tie
   goes to the lower truth row.

An image without truths or without candidates has no foreground. The class target of a matched cell
is the IoU of its box with its truth, at the truth's class. A cell without a match holds label 0 and
index 0 beside a mask of 0.

## YOLOX: the loss

Over the batch, with `N` the matched cells and at least 1:

| Term | Sum over | Value |
| --- | --- | --- |
| Box | The matched cells | `1 - IoU^2`, times `box_gain` in the total |
| Objectness | Every cell | Cross entropy against 1 on a matched cell, 0 elsewhere |
| Class | The matched cells and the classes | Cross entropy against the class target |
| L1 | The matched cells | Absolute difference of the raw outputs and the coded truth |

Each sum is divided by `N`. The coded truth of the L1 term is the inverse of the decoding: the
truth's centre in cells minus the cell, and the logarithm of its sides in cells plus 1e-8. The box
term reads corners in cells, so one graph serves every level. The leaves hold the image's weight where
a term reads a cell and 0 elsewhere, and the graph multiplies by them. The union of the box term's IoU
carries 1e-12, so a cell without a match divides by no zero.

The oracle is the dump of phase 10: the terms and the port gradients of
`tests/vision/training/fixtures/yolox_loss`, which `export_yolox_loss_reference.py` writes by running
YOLOX itself. The dump holds numbers, and its settings are the defaults of `SimOTAConfig`. A central
difference checks each gradient where the file is absent.

## The comparison

The rule of [IMAGING_RULES.md](../DATASETS/IMAGING_RULES.md), section "The comparison", holds for
these seven units.

## Sources

- Ge, Liu, Wang, Li and Sun (2021), "YOLOX: Exceeding YOLO Series in 2021", arXiv 2107.08430.
- Ge, Liu, Li, Yoshie and Sun (2021), "OTA: Optimal Transport Assignment for Object Detection",
  arXiv 2103.14259.
- Zheng, Wang, Liu, Li, Ye and Ren (2020), "Distance-IoU Loss: Faster and Better Learning for
  Bounding Box Regression", AAAI.
