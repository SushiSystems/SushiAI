# modules/layers/train/source/class_loss_objective.cpp

A classification objective is `ClassLossObjective` with two parts and two optional vectors:

- `ClassTerms` (`class_terms.hpp`) emits the [N, C] loss of the logits against the targets and says
  whether a sample sums its terms (softmax) or averages them (sigmoid).
- `ClassTargets` (`class_targets.hpp`, `single_label_targets.hpp`) requires the batch roles, writes
  the [N, C] target leaf and scores the step.
- `class_weights`, one per class, multiplies each class's term.
- A logit offset, one per class, is added to the logits before the terms; `logit_adjusted_ce` uses
  it for `tau * log prior`.

The loss is the mean over the samples. A `type_mask` or `sample_weight` of the selection keeps and
weights samples, as for every objective. A class weight leaves the reduction as it is, which is
PyTorch's rule for probability targets rather than for class indices.

A new loss is a `ClassTerms` implementation and a factory registered in `register_objectives`;
no other class changes.

## Types a training file names

Each reads the selection keys (`output`, `type_mask`, `target`, `sample_weight`) and
`class_weights`, a list of one weight per class.

| `type` | Own keys (default) | Targets | A sample's loss |
| --- | --- | --- | --- |
| `cross_entropy` | `label_smoothing` (0) | `labels` [N] or `soft_labels` | Sum of `-y log p`; accuracy |
| `soft_bce` | | `labels` [N] or `soft_labels` | Mean sigmoid cross entropy; accuracy |
| `focal` | `mode` (`multiclass`), `gamma` (2) | `labels` [N] or `soft_labels` | Sum of `-y (1-p)^gamma log p`; accuracy |
| `focal` | `mode` `multilabel`, `gamma` (2), `alpha` (0.25) | `labels` [N, C] of 0 and 1 | Mean of `alpha_t (1-p_t)^gamma` times the sigmoid cross entropy; macro F1 |
| `varifocal` | `alpha` (0.75), `gamma` (2) | `quality_targets` [N, C] | Mean of the cross entropy against `q`, weighted by `q`, or `alpha p^gamma` where `q = 0` |
| `logit_adjusted_ce` | `class_counts` (required), `tau` (1) | `labels` [N] or `soft_labels` | Cross entropy of `x + tau log(count/total)`; accuracy |
| `symmetric_ce` | `alpha` (0.1), `beta` (1), `log_zero` (-4) | `labels` [N] or `soft_labels` | `-alpha sum y log p - beta sum p log y`, `log 0` read as `log_zero`; accuracy |
| `generalized_ce` | `q` (0.7) | `labels` [N] or `soft_labels` | Sum of `y (1 - p^q) / q`; accuracy |
| `cosine_margin` | `margin_type` (`arcface`), `margin` (0.5, `cosface` 0.35), `scale` (64, `cosface` 30) | `labels` [N] or `soft_labels` | Cross entropy of `scale` times the cosines, the label's cosine replaced by `cos(theta + m)` or `cos theta - m`; accuracy |

`cosine_margin` reads the [N, C] cosines of a `cosine_linear` head.

`cross_entropy` is `CrossEntropyObjective`, which keeps its `nll_loss` graph while it states
neither a mask nor class weights; the others are `ClassLossObjective`. `class_counts` are the
counts of the training split that `sushiai audit` prints. A varifocal objective takes its
quality from the dataset: `layers/train` holds no detection unit, and `vision/training` computes
the IoU quality of its own losses.

## Hard example mining

`ohem` states `keep_fraction` in (0, 1] and `loss`, an objective section with its `type`. It
trains on the weighted mean of the rows whose loss is among the largest fraction of the rows
with a weight above 0, ties kept. A row is a sample of `cross_entropy` and of every loss above,
or a pixel of `pixel_cross_entropy`. The mined objective declares the leaves, feeds them and
scores the step. `emit_hardest_mean` finds the threshold by 48 halvings in the graph, because
the graph has no sort; it costs two sums of the rows per halving and no gradient passes through
it. An objective is minable when it is a `RowLossSource`.

## Ramped sums

`scheduled_sum` is a `sum` whose weights move between epochs. Each term may state
`final_weight`; the section states `ramp_epochs` (required, at least 1) and `ramp_start` (0).
The weight is `weight` up to epoch `ramp_start`, moves linearly and is `final_weight` from epoch
`ramp_start + ramp_epochs` on. Each term reads its weight from a [1] leaf, so no step is
recompiled. A loop states the epoch with `begin_objective_epoch`, which `Trainer::fit` and the
training programs call beside `Data::begin_epoch`; a sum passes it on to its terms. An LR range
test keeps the weights of epoch 0.
