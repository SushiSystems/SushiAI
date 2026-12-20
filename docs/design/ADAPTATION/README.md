# Adaptation

**Status:** Open — phases 1 to 17 planned
**About:** How SushiAI adapts, regularises, distils and quantises a model of any domain: parameter freezing, initialisers, shared layers, adapters, objectives and quantisation-aware training.
**Modules:** modules/layers/nn

## Problem

Training a model from scratch with vanilla cross-entropy is only a fraction of real deep-learning work. Five structural gaps limit model quality, transfer learning, and edge deployment in SushiAI today:

1. `NN::Parameter` (`modules/layers/nn/include/SushiAI/nn/module.hpp`) has no `trainable` flag, and `pair_with_gradients` (`modules/layers/train/source/trainer.cpp`) fails whenever a declared parameter receives no gradient. Backbones cannot be frozen for linear probing, transfer learning, or low-rank adapters.
2. `NN::initialize` (`modules/layers/nn/include/SushiAI/nn/init.hpp`) lacks depth-scaled residual projection init ($\sigma / \sqrt{2L}$), zero-gamma residual norm init, truncated normal draws, and width-scaled muP rules, causing activation variance drift in deep transformers and residual vision stacks.
3. Domain-neutral modern layers (`RMSNorm`, `GroupNorm`, `LayerScale`, `DropPath`, `ConvTranspose2d`, `GatedFeedForward`, `RotaryTurn`) do not exist in `modules/layers/nn`, and `modules/vision/blocks` covers only CNN/YOLO blocks (no ViT or ConvNeXt backbones). Putting rotary or gated FFN blocks inside `language/blocks` alone forces duplication in `vision/blocks` because domain tiers cannot include each other.
4. `layers/train` lacks label smoothing, soft-target cross-entropy (needed by MixUp/CutMix), Focal and Varifocal loss, noise-tolerant losses, online hard example mining, contrastive losses (InfoNCE, SigLIP), knowledge distillation (logit, feature, and EMA-teacher self-distillation), cross-domain temperature calibration, and Test-Time Augmentation.
5. Deploying models to phones and `SushiEngine` needs quantization-aware training (QAT), post-training calibration (PTQ), ternary 1.58-bit weights, and structured pruning with distillation recovery.

## Solution

Rulings made on 2026-12-19. The owner placed the design topics, fixed execution mode as **inline**, and delegated interface and placement decisions to the engineer:

| Subject | Ruling |
| --- | --- |
| Execution mode | Inline: phases run in hierarchy order inside one session. A phase is written and syntax-checked, and waits for the owner's next build |
| Cross-domain sharing | Place `RMSNorm`, `GroupNorm`, `DyT`, `LayerScale`, `DropPath`, `ManifoldHyperConnection` (`mHC`), `AttentionResidual`, `ConvTranspose2d`, `GatedFeedForward`, `RotaryTurn`, and `AdditiveUniformNoise` in `modules/layers/nn` so both `vision/blocks` and `language/blocks` compose them with zero cross-domain includes |
| Freezing contract | Add `bool trainable_ = true` to `NN::Parameter`. Frozen parameters emit leaves with `requires_grad = false`; `pair_with_gradients` skips frozen slots while still refusing an unfrozen parameter with no gradient |
| PEFT surface | Implement `LoRALinear`, `DoRALinear`, `LoRAConv2d`, `rsLoRA` scaling, `LoRA+` asymmetric groups, and `QLoRA` as composable decorators in `modules/layers/nn`, attachable declaratively from `train.json` `"adapters"` and foldable via `sushiai export --merge-adapters` |
| Calibration home | Move `fit_temperature()`, `mean_negative_log_likelihood()`, and `expected_calibration_error()` from `modules/language/training` into `modules/layers/train` (keeping forwarding aliases in `language/training` for API stability) and add Brier score + `.sushi` temperature persistence |
| Quantization | Add `K_FAKE_QUANTIZE` (STE backward) via [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md); keep QAT, LSQ, PTQ calibration, and BitNet b1.58 `TernaryLinear` runnable on SushiBLAS v0.4.2 before packed INT8/INT4 inference kernels land |
| Module ownership | This topic owns `modules/layers/nn`. Its objectives and calibration live in `modules/layers/train`, which [TRAINING_ENGINE](../TRAINING_ENGINE/README.md) owns, and its merge and checkpoint records in `modules/layers/io`, which [MODEL_IMPORT](../MODEL_IMPORT/README.md) owns; a change there keeps that topic's rules |

Rulings made on 2026-12-20 by the engineer, on the owner's instruction that each topic be divided by subject and that obsolete phases be revised:

| Subject | Ruling |
| --- | --- |
| Vision units | The ViT and ConvNeXt blocks, the detection and segmentation quality losses, box fusion and test-time augmentation are phases 6 to 9 of [VISION](../VISION/README.md), which owns the modules they live in. This topic keeps what both domains share |
| Phase size | The five phases of 2026-12-19 each named between seven and twenty units under one criterion. They are split into phases 1 to 17, one unit of work and one criterion each, in dependency order |
| Operations | A phase that needs a graph operation names the [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase that adds it: `K_RANDOM_UNIFORM` (phase 9) for `AdditiveUniformNoise`, `K_FAKE_QUANTIZE` (phase 8) for phases 14 and 16, `K_HADAMARD` (phase 9) for the rotations of phase 15 |

## Literature review

- **Initialization & Scaling:** He et al. (2015) Kaiming; Saxe et al. (2014) Orthogonal init; Radford et al. (2019) GPT-2 $1/\sqrt{2L}$ residual scaling; Goyal et al. (2017) zero-gamma residual norm init; Yang et al. (2022) muP; Touvron et al. (2021) CaiT LayerScale.
- **Modern Layers, Residual Streams & Vision Backbones:** Zhang & Sennrich (2019) RMSNorm; Zhu et al. (CVPR 2025) Dynamic Tanh (`DyT`); Wu & He (2018) GroupNorm; Qiao et al. (2019) Weight Standardization; Huang et al. (2016) Stochastic Depth (`DropPath`); DeepSeek (2025/2026) Manifold-Constrained Hyper-Connections (`mHC`); Multi-Head Attention Residuals (`AttnRes`/`MHAR`, 2026); Shazeer (2020) SwiGLU/GeGLU; Dosovitskiy et al. (2020) ViT; Darcet et al. (2024) ViT Register Tokens; Liu et al. (2022) ConvNeXt; Woo et al. (2023) ConvNeXt-V2; Heo et al. (2024) 2D-RoPE for ViTs.
- **PEFT & Transfer:** Howard & Ruder (2018) Gradual Unfreezing; Hu et al. (2021) LoRA; Kalajdzievski (2023) rsLoRA ($\alpha / \sqrt{r}$ stabilization at high ranks); Hayou et al. (2024) LoRA+ (higher learning rate on matrix $B$ than $A$); Meng et al. (NeurIPS 2024) `PiSSA` SVD initialization; Wang et al. (2024/2025) `LoRA-GA` gradient-aligned initialization; Liu et al. (2024) DoRA; Dettmers et al. (2023) QLoRA.
- **Objectives, SSL, Detection & Distillation:** Szegedy et al. (2016) Label Smoothing; Wightman et al. (2021) / Touvron et al. (2022) `timm` / DeiT-III `SoftTargetBCE`; Lin et al. (2017) Focal Loss; Zhang et al. (2021) Varifocal Loss; Ultralytics YOLO26 (2025/2026) `ProgLoss` and `STAL`; Huang et al. (CVPR 2025) `DEIM` Matchability-Aware Loss (`MAL`); Peng et al. (ICLR 2025) `D-FINE` Fine-grained Distribution Refinement (`FDR` / `GO-LSD`); Menon et al. (2021) Logit-Adjusted Cross-Entropy; Liang et al. (2021) R-Drop; Deng et al. (2019) ArcFace/CosFace; Wang et al. (2019) Symmetric Cross-Entropy; Zhang & Sabuncu (2018) Generalized Cross-Entropy; Shrivastava et al. (2016) OHEM; Abraham & Khan (2019) Focal-Tversky Loss; van den Oord et al. (2018) InfoNCE; Zhai et al. (2023) SigLIP; Hinton et al. (2015) Knowledge Distillation; Agarwal et al. (2024) `GKD` Reverse-KL / Generalized JSD On-Policy Distillation; Romero et al. (2015) FitNets feature distillation; Caron et al. (2021) DINO; Siméoni et al. / Meta AI (2025) `DINOv3` Gram Anchoring; Assran et al. (2023/2025) `I-JEPA` / `V-JEPA 2`; Guo et al. (2017) Temperature Scaling.
- **Quantization & Pruning:** Jacob et al. (2018) QAT STE; Esser et al. (2020) LSQ learned step size; Tabesh et al. (MLSys 2026) `CAGE` curvature-aware QAT gradient estimation; Liu et al. / Meta (2025) `ParetoQ` unified 1-to-4-bit QAT; Ashkboos et al. (2024) `QuaRot` Hadamard outlier rotation; Liu et al. (ICLR 2025) `SpinQuant` Cayley-learned rotations; Xiao et al. (2023) SmoothQuant; Lin et al. (2024) AWQ; Ma et al. (2024) BitNet b1.58 ternary weights.

## Design

Two companion pages hold the detailed interfaces, math, configuration grammar, and SOLID/layering contracts:

- [MODERN_LAYERS_AND_INIT.md](MODERN_LAYERS_AND_INIT.md), phases 1 to 6: parameter freezing, the initialisers, the shared `layers/nn` layers (`RMSNorm`, `DyT`, `GroupNorm`, `LayerScale`, `DropPath`, `ConvTranspose2d`, `GatedFeedForward`, `RotaryTurn`, `ManifoldHyperConnection`, `AttentionResidual`) and cross-domain calibration.
- [PEFT_DISTILLATION_AND_QAT.md](PEFT_DISTILLATION_AND_QAT.md), phases 7 to 17: LoRA, rsLoRA, LoRA+, DoRA, QLoRA, adapter merging, the quality, noisy-label, contrastive and distillation objectives, QAT with LSQ, PTQ calibration, BitNet b1.58, and structured pruning.

### Module and include boundaries

| Module | Owns in this design | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `layers/nn` | `Parameter::set_trainable`, init policies, `RMSNorm`, `GroupNorm`, `DyT`, `LayerScale`, `DropPath`, `ManifoldHyperConnection` (`mHC`), `AttentionResidual`, `ConvTranspose2d`, `Conv2d` Weight Standardization, `GatedFeedForward`, `RotaryTurn`, `AdditiveUniformNoise`, `LoRALinear` (`PiSSA`), `DoRALinear`, `LoRAConv2d`, `FakeQuantLinear`/`Conv2d`, `TernaryLinear` | `config`, `dtype`, `failure`, `graph`, `seam`, `shape` (`allocation`, `execution` private) | `layers/train`, `layers/io`, `vision/*`, `language/*` |
| `layers/train` | `fit_temperature`, `expected_calibration_error`, Brier score, `calibrate_lora_ga` (`LoRA-GA`), universal `sample_weight` / `class_weight` support, `ScheduledSumObjective` (`ProgLoss` term schedules), Label Smoothing, Soft-CE, `SoftTargetBCE`, Focal, generic `Varifocal` (quality role, wired to IoU by [VISION](../VISION/README.md) phase 7), Logit-Adjusted CE, R-Drop, Cosine Margin, Symmetric/Generalized CE, OHEM, InfoNCE, SigLIP, `DistillationObjective` (Forward/Reverse KL, Generalized JSD, Feature, EMA-Teacher, `DINOv3` Gram Anchoring, `I-JEPA` Latent Prediction), `QuantizationCalibrator` (`QuaRot`/`SpinQuant` rotations), `Pruner` | `config`, `data`, `dtype`, `failure`, `graph`, `nn`, `optim`, `seam`, `shape` (`allocation`, `autograd`, `execution`, `profile` private in `.cpp` only) | `layers/io`, `vision/*`, `language/*`, `profile/profile.hpp` or `autograd/*` in public headers |
| `layers/io` | Adapter weight merge (`merge_adapters`), quantized scale and calibration temperature serialization in `.sushi`, adapter-only lightweight checkpoints | `config`, `dtype`, `failure`, `nn`, `optim`, `shape` (`allocation`, `seam` private) | `layers/train`, `vision/*`, `language/*` |

## Phases

Inline execution, hierarchy first: `layers/nn` before `layers/train` before `layers/io`. Each phase names the test that closes it.

| Id | Phase | State |
| --- | --- | --- |
| 1 | Parameter freezing: NN::Parameter::set_trainable, the freeze rules of a training file and the skip in pair_with_gradients. Done when: a frozen layer emits no backward node, its values are unchanged after a step, and an unfrozen parameter without a gradient is still refused | planned |
| 2 | Initialisers: truncated normal, orthogonal, residual-depth scaling, zero residual norm, prior-probability bias and muP. Done when: each draw under a fixed seed has its stated bounds, moments or orthogonality | planned |
| 3 | Calibration in layers/train: fit_temperature, mean_negative_log_likelihood, expected_calibration_error and brier_score, with language/training forwarding to them. Done when: a classifier of either domain fits a temperature through train/calibration.hpp | planned |
| 4 | Normalisation and scaling layers in nn: RMSNorm, DyT, GroupNorm, LayerScale, DropPath and the weight standardisation of Conv2d. Done when: each passes its gradient check and traces from a model-file row | planned |
| 5 | Projection layers in nn: GatedFeedForward, RotaryTurn and ConvTranspose2d, and AdditiveUniformNoise over K_RANDOM_UNIFORM. Done when: each passes its gradient check, and the noise layer is the identity in evaluation | planned |
| 6 | Residual-stream layers in nn: ManifoldHyperConnection and AttentionResidual. Done when: a hyper-connection's mixing matrix is doubly stochastic after its Sinkhorn steps and both layers pass their gradient checks | planned |
| 7 | The LoRA family: LoRALinear, LoRAConv2d, rsLoRA scaling, LoRA+ groups, the adapters key of a training file, adapter-only checkpoints and merge_adapters. Done when: an adapter run trains only adapter slots, equals the base model at step 0, and a merged file matches the adapted outputs to 1e-5 | planned |
| 8 | DoRALinear and the data-driven starts PiSSA and LoRA-GA. Done when: each equals the base model at step 0 and DoRA's merged weight matches its adapted outputs to 1e-5 | planned |
| 9 | QLoRA: a frozen base stored as packed NF4 with float32 adapters. Done when: the dequantised base is within the NF4 step of its float form and only adapter slots train | planned |
| 10 | Classification objectives: label smoothing and soft targets on cross_entropy, soft_bce, focal, varifocal, logit_adjusted_ce, symmetric_ce and generalized_ce, each with class_weights and the sample_weight role. Done when: each passes its gradient check and composes inside SumObjective | planned |
| 11 | Wrapping objectives: rdrop, cosine_margin, ohem and ScheduledSumObjective. Done when: each passes its gradient check and a scheduled sum moves its weights from StepScalars without a recompile | planned |
| 12 | Contrastive objectives: infonce and siglip. Done when: each passes its gradient check and its loss falls on a batch of paired embeddings | planned |
| 13 | DistillationObjective: forward and reverse KL, generalised JSD, feature distillation, the EMA teacher, Gram anchoring and latent prediction. Done when: each mode passes its gradient check and a student's divergence from a frozen teacher falls | planned |
| 14 | Quantisation-aware training: FakeQuantLinear and FakeQuantConv2d over K_FAKE_QUANTIZE with LSQ steps, the ParetoQ grids and the CAGE correction. Done when: a 4-bit model passes its gradient check, converges on a fixture and exports its scales | planned |
| 15 | Post-training calibration: QuantizationCalibrator with MinMax, Percentile, SmoothQuant and AWQ, and the QuaRot and SpinQuant rotations. Done when: each calibrated model's output error is under the bound its test derives from the bit width | planned |
| 16 | TernaryLinear (BitNet b1.58). Done when: its weights are in {-1, 0, 1} times one scale, its gradient check passes and its packed weights round-trip a .sushi file | planned |
| 17 | StructuredPruner with distillation recovery. Done when: a pruned ModelSpec has the stated widths and recovers a fixture's accuracy under DistillationObjective | planned |

### Work

<!-- work:begin -->
No open work.
<!-- work:end -->

## Open questions

None.
