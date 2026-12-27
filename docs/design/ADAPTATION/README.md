# Adaptation

**Status:** Open — phases 4, 5 to be verified

**About:** How SushiAI adapts, regularises, distils and quantises a model of any domain: parameter freezing, initialisers, shared layers, adapters, objectives and quantisation-aware training.
**Modules:** modules/layers/nn

## Problem

Training from scratch with plain cross-entropy is a small part of real work on a model. Model
quality, transfer learning and edge deployment bring five needs:

1. Freezing a backbone for a linear probe, transfer learning or a low-rank adapter needs a
   parameter that can be held still while its neighbours train.
2. `NN::initialize` needs depth-scaled residual projections, a zero residual norm and truncated
   normal draws, or activation variance drifts in deep transformers and residual vision stacks.
3. The layers that modern backbones share (`RMSNorm`, `GroupNorm`, `LayerScale`, `DropPath`,
   `ConvTranspose2d`, `GatedFeedForward`, `RotaryTurn`) belong below the domains: domain tiers
   cannot include each other, so a copy in `language` or `vision` could not be shared.
4. A training recipe asks for label smoothing, soft targets (MixUp and CutMix need them), focal
   and varifocal losses, noise-tolerant losses, hard example mining, contrastive losses,
   distillation and probability calibration.
5. Running on phones and in `SushiEngine` needs quantisation-aware training, post-training
   calibration and structured pruning with recovery.

## Solution

Rulings made on 2026-12-19. The owner placed the design topics, fixed the execution mode as
**inline**, and delegated interface and placement decisions to the engineer:

| Subject | Ruling |
| --- | --- |
| Execution mode | Inline: phases run in dependency order in one session. A phase is written and syntax-checked, and waits for the owner's next build |
| Cross-domain sharing | `RMSNorm`, `GroupNorm`, `LayerScale`, `DropPath`, `ConvTranspose2d`, `GatedFeedForward` and `RotaryTurn` live in `modules/layers/nn`, so `vision/blocks` and `language/blocks` compose them with no cross-domain include |
| Freezing contract | `NN::Parameter` carries `trainable`. A frozen parameter emits a leaf with `requires_grad = false`; `pair_with_gradients` skips it and still refuses an unfrozen parameter with no gradient. The freeze rules live in `layers/train` with the name patterns of `optim`; a thaw rebuilds the step and carries its state by name |
| Adapters | `NN::LoraAdapter` and `NN::DoraAdapter` sit in the `AdapterSlot` of `Linear` and `Conv2d`, with rsLoRA scaling and LoRA+ groups, attached by the `adapters` key of a training file and folded into plain weights by `sushiai export --merge-adapters` |
| Calibration home | `fit_temperature`, `mean_negative_log_likelihood` and `expected_calibration_error` move from `language/training` to `layers/train`, with forwarding aliases left behind, and gain a Brier score and a temperature stored in the `.sushi` file |
| Quantisation | `K_FAKE_QUANTIZE` with a straight-through gradient ([GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 7) carries training with 2 to 8 bits. Post-training calibration covers INT8 scales for convolutional networks |
| Module ownership | This topic owns `modules/layers/nn`. Its objectives and calibration live in `layers/train`, which [TRAINING_ENGINE](../TRAINING_ENGINE/README.md) owns, and its merge and checkpoint records in `layers/io`, which [MODEL_IMPORT](../MODEL_IMPORT/README.md) owns; a change there keeps that topic's rules |
| Vision units | The ViT and ConvNeXt blocks, the detection and segmentation quality losses, box fusion and test-time augmentation are phases 6 to 9 of [VISION](../VISION/README.md), which owns their modules. This topic keeps what both domains share |

## Literature review

- **Initialisation.** He et al. (2015), Kaiming; Saxe et al. (2014), orthogonal; Radford et al.
  (2019), the $1/\sqrt{2L}$ residual scaling of GPT-2; Goyal et al. (2017), zero-gamma residual
  norms.
- **Layers.** Zhang and Sennrich (2019), RMSNorm; Wu and He (2018), GroupNorm; Qiao et al.
  (2019), weight standardisation; Huang et al. (2016), stochastic depth; Touvron et al. (2021),
  LayerScale; Shazeer (2020), SwiGLU and GeGLU.
- **Transfer.** Howard and Ruder (2018), gradual unfreezing; Hu et al. (2021), LoRA;
  Kalajdzievski (2023), rsLoRA; Hayou et al. (2024), LoRA+; Liu et al. (2024), DoRA.
- **Objectives.** Szegedy et al. (2016), label smoothing; Lin et al. (2017), focal loss; Zhang
  et al. (2021), varifocal loss; Menon et al. (2021), logit adjustment; Wang et al. (2019),
  symmetric cross-entropy; Zhang and Sabuncu (2018), generalised cross-entropy; Deng et al.
  (2019), ArcFace; Shrivastava et al. (2016), hard example mining; van den Oord et al. (2018),
  InfoNCE; Zhai et al. (2023), SigLIP.
- **Distillation and calibration.** Hinton et al. (2015), knowledge distillation; Romero et al.
  (2015), FitNets; Caron et al. (2021), DINO; Agarwal et al. (2024), reverse KL and generalised
  Jensen-Shannon; Guo et al. (2017), temperature scaling.
- **Quantisation and pruning.** Jacob et al. (2018), straight-through training; Esser et al.
  (2020), learned step size; Zhu and Gupta (2018), cubic sparsity schedules.

## Design

Two pages hold the interfaces, the math, the configuration grammar and the layering contracts:

- [MODERN_LAYERS_AND_INIT.md](MODERN_LAYERS_AND_INIT.md), phases 1 to 5: parameter freezing, the
  initialisers, the shared `layers/nn` layers and cross-domain calibration.
- [PEFT_DISTILLATION_AND_QAT.md](PEFT_DISTILLATION_AND_QAT.md), phases 6 to 14: adapters and their
  merging, the quality, noisy-label, contrastive and distillation objectives, quantisation and
  structured pruning.

### Module and include boundaries

| Module | Owns in this design | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `layers/nn` | `Parameter::set_trainable`, initialisation policies, `RMSNorm`, `GroupNorm`, `LayerScale`, `DropPath`, `ConvTranspose2d`, weight standardisation of `Conv2d`, `GatedFeedForward`, `RotaryTurn`, `LoraAdapter`, `DoraAdapter`, `FakeQuantAdapter` | `config`, `dtype`, `failure`, `graph`, `seam`, `shape` (`allocation`, `execution` private) | `layers/train`, `layers/io`, `vision/*`, `language/*` |
| `layers/train` | `fit_temperature`, `expected_calibration_error`, Brier score, `class_weights` and `sample_weight` support, the objectives of phases 8 to 11, `QuantizationCalibrator`, the structured pruning functions | `config`, `data`, `dtype`, `failure`, `graph`, `nn`, `optim`, `seam`, `shape` (`allocation`, `autograd`, `execution`, `profile` private in `.cpp` only) | `layers/io`, `vision/*`, `language/*`, `profile/profile.hpp` or `autograd/*` in public headers |
| `layers/io` | `merge_adapters`, adapter-only checkpoints, quantisation scales and the calibration temperature in `.sushi` | `config`, `dtype`, `failure`, `nn`, `optim`, `shape` (`allocation`, `seam` private) | `layers/train`, `vision/*`, `language/*` |

### Set aside

| Feature | Why it is not planned |
| --- | --- |
| muP initialisation | Carries hyperparameters across model widths, which a single-GPU trainer does not sweep. `Train::MuPAssigner`, already built, stays with [TRAINING_ENGINE](../TRAINING_ENGINE/README.md) |
| DyT | A normalisation substitute of one recent paper; `RMSNorm` covers the need |
| mHC, attention residuals | Research residual schemes with no measured gain at this scale |
| PiSSA, LoRA-GA | Start-up variants that need a singular value decomposition per layer; plain LoRA and DoRA cover the gain |
| QLoRA | Saves memory on language-model bases far larger than the models trained here |
| R-Drop, NEFTune noise | Text fine-tuning regularisers |
| Gram anchoring, latent prediction (I-JEPA) | Self-supervised research on very large patch grids |
| ParetoQ, CAGE, SmoothQuant, AWQ, QuaRot, SpinQuant | Low-bit methods for language models; learned step sizes and MinMax or percentile calibration serve convolutional networks |
| BitNet ternary weights | No runtime of this stack executes them faster than INT8 |

## Phases

Dependency order: `layers/nn` before `layers/train` before `layers/io`.

| Id | Phase | State |
| --- | --- | --- |
| 1 | Parameter freezing: `NN::Parameter::set_trainable`, the freeze rules of a training file and the skip in `pair_with_gradients`. Done when: a frozen layer emits no backward node, its values are unchanged after a step, and an unfrozen parameter without a gradient is still refused | verified |
| 2 | Initialisers: truncated normal, orthogonal, residual-depth scaling, zero residual norm and prior-probability bias, chosen by the `initialization` key of a training file. Done when: each draw under a fixed seed has its stated bounds, moments or orthogonality, and two runs of one file start from the same weights | verified |
| 3 | Calibration in `layers/train`: temperature fitting, negative log-likelihood, expected calibration error and Brier score, with `language/training` forwarding to them. Done when: a classifier of either domain fits a temperature through `train/calibration.hpp` | verified |
| 4 | Normalisation and scaling layers in `nn`: `RMSNorm`, `GroupNorm`, `LayerScale`, `DropPath` and the weight standardisation of `Conv2d`. Done when: each passes its gradient check and traces from a model-file row. Missing: the gradient checks of `DropPath` and of the weight standardisation | building |
| 5 | Projection layers in `nn`: `GatedFeedForward`, `RotaryTurn` and `ConvTranspose2d`. Done when: each passes its gradient check and traces from a model-file row. Missing: the gradient check of `RotaryTurn` | building |
| 6 | LoRA: `LoraAdapter` on `Linear` and `Conv2d`, rsLoRA scaling, LoRA+ groups, the `adapters` key of a training file, adapter-only checkpoints and `merge_adapters`. Waits on: 1. Done when: an adapter run trains only adapter slots, equals the base model at step 0, and a merged file matches the adapted outputs to 1e-5 | verified |
| 7 | DoRA: `DoraAdapter`. Waits on: 6. Done when: it equals the base model at step 0 and its merged weight matches its adapted outputs to 1e-5 | verified |
| 8 | Classification objectives: label smoothing and soft targets on `cross_entropy`, `soft_bce`, `focal`, `varifocal`, `logit_adjusted_ce`, `symmetric_ce` and `generalized_ce`, each with `class_weights` and the `sample_weight` role. Done when: each passes its gradient check and composes inside `SumObjective` | verified |
| 9 | Wrapping objectives: `cosine_margin`, `ohem` and `ScheduledSumObjective`. Waits on: 8. Done when: each passes its gradient check and a scheduled sum moves its weights from step scalars without a recompile | verified |
| 10 | Contrastive objectives: `infonce` and `siglip`. Done when: each passes its gradient check and its loss falls on a batch of paired embeddings | verified |
| 11 | `DistillationObjective`: forward and reverse KL, generalised Jensen-Shannon, feature distillation and the EMA teacher. Done when: each mode passes its gradient check and a student's divergence from a frozen teacher falls | verified |
| 12 | Quantisation-aware training: `FakeQuantAdapter` over `K_FAKE_QUANTIZE` on `Linear` and `Conv2d`, 2 to 8 bits, with learned step sizes as an option. Waits on: [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 7. Done when: a 4-bit and an 8-bit model pass their gradient checks, converge on a fixture and export their scales | verified |
| 13 | Post-training calibration: `QuantizationCalibrator` with MinMax and percentile scales. Done when: each calibrated model's output error is under the bound its test derives from the bit width | verified |
| 14 | Structured channel pruning with distillation recovery. Waits on: 11. Done when: a pruned `ModelSpec` has the stated widths and recovers a fixture's accuracy under `DistillationObjective` | verified |
| 15 | Post-training quantisation of a float model: `sushiai quantize` fits its scales from a training file without training, and `sushiai inference --training` rounds weights and activations onto them. Waits on: 12, 13. Done when: a quantised classifier keeps the float accuracy within the test bound and unfitted scales are refused | verified |
| 16 | Weights into another class count: a `fresh_weights` list in a training file (training format 7) names records that are initialised instead of loaded; any other missing, extra or misshapen tensor still refuses the run. Done when: a one-class YOLOX checkpoint loads into a three-class model with its class convolutions fresh, and a name that matches no record is refused | verified |

### Work

<!-- work:begin -->
No open work.
<!-- work:end -->

## Open questions

None.
