# Backbones, detection quality and test-time augmentation

Detail page for [VISION](README.md) phases 6 to 9. The layers these units are built from (`RMSNorm`, `LayerScale`, `DropPath`, `GatedFeedForward`, `RotaryTurn`) are in `modules/layers/nn` and belong to [ADAPTATION](../ADAPTATION/MODERN_LAYERS_AND_INIT.md); no unit here includes a header of `modules/language`.

## 1. Transformer and ConvNeXt backbones (`modules/vision/blocks`), phase 6

Registered in `Vision::register_nodes()` beside existing YOLO blocks, using `layers/nn` primitives only (zero `language/*` includes):

- **`PatchEmbed` (`"patch_embed"`):** Strided `Conv2d` with `kernel = stride = patch_size` followed by reshape `[N, H/P, W/P, D]` to `[N, T, D]`, optional `LayerNorm`/`RMSNorm`, and optional learnable **`register_tokens`** (default `0`, typically `4`; Darcet et al., 2024) prepended to the patch sequence to eliminate high-norm artifact tokens in dense ViT feature maps.
- **`RotaryEmbedding2D`:** Generates axial 2D cosine/sine tables (`height_dim = head_dim / 2`, `width_dim = head_dim / 2`) as host tables and applies `NN::RotaryTurn`, supporting arbitrary non-square image resolutions.
- **`ViTBlock` (`"vit_block"`):** Pre-norm (`LayerNorm` or `RMSNorm`) multi-head self-attention (with optional `QK-Norm`, `RotaryEmbedding2D`, and `K_SDPA`) + `LayerScale` + `DropPath`, followed by pre-norm `FeedForward` or `NN::GatedFeedForward` (`SwiGLU`) + `LayerScale` + `DropPath`.
- **`ConvNeXtBlock` (`"convnext_block"`):** `7x7` `DepthwiseConv2d` -> `LayerNorm`/`RMSNorm` -> `1x1` inverted bottleneck (4x expansion) -> `GELU` -> optional Global Response Normalization (`GRN`, ConvNeXt-V2) -> `1x1` projection -> `LayerScale` -> `DropPath` + residual skip.
- **`SqueezeExcite` (`"squeeze_excite"`):** `GlobalAvgPool` -> channel squeeze/excite `Linear`s -> `Sigmoid` -> `K_BROADCAST_MUL` channel recalibration.

## 2. Detection and segmentation quality (`modules/vision/detect`, `modules/vision/training`), phases 7 and 8

`modules/vision/detect` and `modules/vision/training` gain four quality mechanisms beside the existing detection and segmentation losses. Each builds on an objective of [ADAPTATION](../ADAPTATION/PEFT_DISTILLATION_AND_QAT.md) (`focal`, `varifocal`, `ScheduledSumObjective`, `DistillationObjective`):
- **`FocalTverskyObjective` (`"focal_tversky"`, `vision/training` beside `dice_objective.cpp`):** Tunable false-positive/false-negative balance $(\alpha, \beta)$ and focusing exponent $\gamma$ (Abraham & Khan, 2019) for heavily imbalanced semantic segmentation masks where symmetric Dice struggles on small structures.
- **Small-Target-Aware Label Assignment (`STAL`; Ultralytics YOLO26, `vision/detect/source/free/assigner.cpp`):** During candidate assignment only, temporarily floors tiny ground-truth boxes smaller than a configurable pixel threshold (default `8 px`) up to a reference matching size (default `16 px`) so small objects receive positive matches without starving of gradients, while preserving exact unscaled coordinates for box regression loss.
- **Progressive Loss Balancing (`ProgLoss`; Ultralytics YOLO26, `vision/training`):** Uses `Train::ScheduledSumObjective` to shift loss weighting smoothly across epochs from one-to-many dense supervision heads (high early recall and feature stability) to one-to-one NMS-free inference heads (deterministic edge deployment with zero post-processing NMS).
- **Matchability-Aware Loss (`"mal"`; DEIM, CVPR 2025) and Localization Self-Distillation (`"go_lsd"`; D-FINE, ICLR 2025) (`vision/training`):** Scales positive match classification loss smoothly by IoU-derived matchability under dense one-to-one matching (`MAL`), and distills final-stage refined box-edge distributions (on top of existing `distribution_focal_loss.cpp`) backward into shallower decoder stages (`GO-LSD`).

## 3. Box fusion and test-time augmentation (`modules/vision/detect`, `modules/vision/inference`), phase 9

- **`Vision::Detect::WeightedBoxFusion` (`modules/vision/detect`, beside `detections_nms.cpp`):** Pure box-fusion algorithm (Solovyev et al., 2021) taking decoded box lists across views/models and fusing matched clusters by confidence-weighted coordinate averaging. Lives in `vision/detect` (`PUBLIC_DEPENDS config failure`) so it stays decoupled from inference sessions and unit-testable directly.
- **`Vision::Inference::TTAConfig` (`modules/vision/inference`):** Configures views (original, horizontal flip, optional scales `[0.83, 1.0, 1.17]`):
  - **Classification / Segmentation:** Runs pre-compiled `EvaluationStep`s (one per scale) over each view, un-flips/resizes logits back to canonical space, and averages probabilities.
  - **Detection:** Un-transforms predicted boxes from each view back into source pixel coordinates and merges via `Vision::Detect::WeightedBoxFusion` or NMS before mAP scoring.
