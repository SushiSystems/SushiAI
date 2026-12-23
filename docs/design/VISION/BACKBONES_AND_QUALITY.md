# Backbones, detection quality and test-time augmentation

Detail page for [VISION](README.md) phases 6 to 9. The layers these units are built from (`RMSNorm`, `LayerScale`, `DropPath`, `GatedFeedForward`, `RotaryTurn`) are in `modules/layers/nn` and belong to [ADAPTATION](../ADAPTATION/MODERN_LAYERS_AND_INIT.md); no unit here includes a header of `modules/language`.

## 1. Transformer and ConvNeXt backbones (`modules/vision/blocks`), phase 6

Registered in `Vision::register_nodes()` beside the YOLO blocks, using `layers/nn` primitives only
(no `modules/language` header):

- **`PatchEmbed` (`"patch_embed"`):** a `patch` by `patch` convolution of stride `patch` to
  `[N, T, D]`, an optional layer or RMS norm, and optional learnable `registers` (default 0; Darcet
  et al., 2024) put before the patches.
- **`RotaryEmbedding2D`:** the first half of each head's pairs turns by the patch's row and the second
  half by its column, from host tables of `NN::rotary_grid_tables`; the grid need not be square.
  It is on by default in `vit_block`, so a ViT needs no position table and no class token.
- **`ViTBlock` (`"vit_block"`):** `x + drop_path(ls1(attn(norm1(x))))`, then the same around the
  feed-forward. `TokenAttention` composes queries, keys and values from `matmul` and `softmax`, with
  optional QK norm; `K_SDPA` of [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 5 replaces
  that composition when it lands. `TokenFeedForward` is a GELU MLP or `NN::GatedFeedForward`
  (SwiGLU), and `TokenNorm` a layer or an RMS norm.
- **`TokenPool` (`"token_pool"`):** the mean of the patch tokens, which a classifier reads after a
  `layernorm` row. It replaces a class token.
- **`ConvNeXtBlock` (`"convnext_block"`):** a `7x7` depthwise convolution with a bias, a norm, a
  4x inverted bottleneck of two linear layers around GELU with optional `GlobalResponseNorm`
  (ConvNeXt V2), `LayerScale` from 1e-6, `DropPath` and the residual.
- **`SqueezeExcite` (`"squeeze_excite"`):** the spatial mean, two linear layers with a ReLU between,
  a sigmoid, and the product over the channels.

`applications/examples/vit_tiny` and `applications/examples/convnext_tiny` hold the two model files.

## 2. Detection and segmentation quality (`modules/vision/detect`, `modules/vision/training`), phases 7 and 8

`modules/vision/detect` and `modules/vision/training` gain quality mechanisms beside the existing
detection and segmentation losses:

- **`FocalTverskyObjective` (`"focal_tversky"`, `vision/training` beside `dice_objective.cpp`):**
  `false_positive_weight` (0.3), `false_negative_weight` (0.7) and a focusing exponent `gamma`
  (4/3), a class's miss raised to `1 / gamma` (Abraham and Khan, 2019), for masks whose small
  structures symmetric Dice misses. It shares the leaves of `dice`.
- **Small-target-aware assignment (STAL, `vision/detect/source/free/assigner.cpp`):** during
  candidate assignment only, a ground-truth side below `stride_val` (16 px by default) is raised to
  `stride_val`; the box term reads the exact box. This is the rule of Ultralytics `tal.py`
  (read 2026-12-23), so the assigner holds no second, smaller threshold.
- **ProgLoss:** `FreeBranchWeights` moves the one-to-many weight from 0.8 to 0.1 over the run's
  epochs and gives the one-to-one branch the rest of 1. Both branches belong to one objective, so
  the weights are two leaves the step writes and not a `Train::ScheduledSumObjective`.
- **Class losses (`FreeClassLoss`, `"class_loss"` of the `anchor_free` section):** `bce` against the
  task-aligned score (the default), `varifocal` with the box IoU as its quality target, and `mal`,
  the matchability-aware loss of DEIM (cross entropy against `q^gamma`, negatives weighted by
  `p^gamma` with no gradient through the weight, gamma 1.5). `q` is the IoU of the decoded box with
  its target and carries no gradient. All three keep the `target_scores_sum` normaliser.

## 3. Box fusion and test-time augmentation (`modules/vision/detect`, `modules/vision/inference`), phase 9

- **Weighted box fusion (`fuse_weighted_boxes`, `vision/detect`):** Solovyev et al., 2021. A row
  joins the cluster of its class it overlaps above the threshold; a cluster's box is the
  score-weighted mean and its score the mean times `min(rows, views) / views`. One view has nothing
  to fuse and comes back by score. It is pure host code, tested without a session.
- **`BoxMerger` (`vision/detect`):** the merge is an interface with two kinds, the fusion and a
  class-wise suppression, so a third merge is one more kind.
- **`TTAConfig` (`vision/inference`):** scales, horizontal mirroring and the stride a scaled side is
  a multiple of. A view is made and its answer restored on the host; the views of one scale share
  one compiled `EvaluationStep` over the loaded state.
- **Detection:** `detect_with_views` restores each view's boxes to input pixels and hands the lists
  of one image to the merger before mAP.
- **Classification and segmentation:** `score_with_views` restores each view's logits to one map,
  turns them into probabilities and averages them.
- **`ViewDetector` and `ViewScorer`:** the merging depends on these interfaces only; their step
  kinds bind a `DetectionDecoder` or one output at the view's size.
- **`sushiai inference --tta <scales>`** runs a classifier or detector report over the views. A
  training run's `validation` pass runs none, so a checkpoint is chosen on the plain input.
