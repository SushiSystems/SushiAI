# PEFT adapters, quality objectives, distillation, and quantization

Detail page for [ADAPTATION](README.md) phases 7 to 17. Covers LoRA/DoRA/QLoRA adapters and weight merging, regularization and noisy-label objectives, contrastive and distillation training, QAT/PTQ, BitNet b1.58, and structured pruning.

## 1. Parameter-efficient fine-tuning (`modules/layers/nn`, `modules/layers/io`)

### Adapter decorators (`NN::LoRALinear`, `NN::DoRALinear`, `NN::LoRAConv2d`)

Each adapter wraps an existing frozen `Linear` or `Conv2d` (keeping its exact base parameter names so pretrained `.sushi` weights load without a rename map) and adds low-rank trainable child parameters `lora_a` and `lora_b`:

- **LoRA (Hu et al., 2021):** $y = W_0 x + s \cdot B(A(\mathrm{dropout}(x)))$ where $A \in \mathbb{R}^{r \times d_{\text{in}}}$ initializes from Kaiming uniform, $B \in \mathbb{R}^{d_{\text{out}} \times r}$ initializes to zero (so step 0 equals the pretrained base model bit-for-bit), and scaling $s = \alpha / r$.
- **PiSSA (`"init": "pissa"`; Meng et al., NeurIPS 2024):** Runs host-side SVD inside `layers/nn` on static $W_0 = U S V^\top$ once at adapter attachment, initializes trainable $A = U_{[:,:r]} S_{[:r,:r]}^{1/2}$ and $B = S_{[:r,:r]}^{1/2} V_{[:,:r]}^\top$ (with scale $s = 1$), and freezes the residual $W_{\text{res}} = W_0 - B A$. Preserves exact step-0 base outputs while converging faster than random-noise LoRA and lowering quantization residual under QLoRA (`QPiSSA`).
- **LoRA-GA (`"init": "lora_ga"`; Wang et al., 2024/2025):** Orchestrated in `layers/train` (`Train::calibrate_lora_ga()`, keeping `layers/nn` free of any `autograd`/`train` dependency): computes full-parameter gradients $G = \nabla_W \mathcal{L}(W_0)$ over one calibration batch before training and initializes $A, B$ from the top-$r$ singular vectors of $G$ (subtracting $s B A$ from $W_0$ to preserve step-0 outputs), aligning step-0 LoRA updates with full fine-tuning direction.
- **rsLoRA (`"rank_stabilized": true`; Kalajdzievski, 2023):** Sets $s = \alpha / \sqrt{r}$, preventing gradient vanishing/explosion at ranks $r \ge 32$.
- **LoRA+ (Hayou et al., 2024):** Assigns `lora_b` parameters to a `ParameterGroup` with `lr_scale = ratio` (default `4.0` to `16.0`) via `Train::ParameterGroupAssigner` ([TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md](../TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md)), accelerating adapter convergence with zero extra parameters.
- **DoRA (`"type": "dora"`; Liu et al., 2024):** Adds a trainable per-output-channel magnitude vector $m \in \mathbb{R}^{d_{\text{out}}}$ initialized to $\|W_0\|_c$ and computes $W' = m \cdot \frac{W_0 + s B A}{\|W_0 + s B A\|_c}$ (implemented cleanly in the graph via existing `K_MATMUL`, `K_ADD`, `K_SQRT`, `K_BROADCAST_DIV`, `K_BROADCAST_MUL`).
- **QLoRA (`"quantize_base": "nf4"`):** Stores frozen $W_0$ as `Int32`-packed 4-bit NormalFloat (NF4) nibbles (8 weights per `Int32` word, avoiding any new SushiBLAS `DataType` on v0.4.2) plus per-group (size 64 or 128) `Float32` scales. A `core/device_kernels` launcher dequantizes $W_0$ into a temporary scratch matrix before `BLASOps::gemm` while keeping `lora_a`, `lora_b`, and optimizer states in FP32, cutting base-model VRAM by ~4x on 6 to 12 GB GPUs immediately and upgrading to fused packed INT4 GEMM in `GRAPH_CAPABILITIES` phase 15.

### Declarative attachment and zero-overhead merging

`train.json` attaches adapters without editing `model.json`:

```json
"adapters": {
  "type": "dora",
  "rank": 16,
  "alpha": 32.0,
  "rank_stabilized": true,
  "dropout": 0.05,
  "lora_plus_ratio": 4.0,
  "targets": ["*.qkv", "*.proj", "*.expand"]
}
```
Source: not compiled

- **Adapter-only checkpoints:** `IO::save_adapter_checkpoint` writes only trainable adapter tensors (kilobytes to a few megabytes instead of full model weights).
- **Zero-overhead merge (`sushiai export --merge-adapters`):** `IO::merge_adapters` in `modules/layers/io` folds $W_{\text{merged}} = W_0 + s B A$ (or DoRA's rescaled $W'$) into plain `Linear`/`Conv2d` records and writes a standard `.sushi` checkpoint runnable by `sushiai inference` and `SushiEngine` with zero adapter overhead.

## 2. Quality-improving training objectives (`modules/layers/train`)

Every objective below implements `Train::Objective`, registers in `Train::register_objectives()`, composes inside `SumObjective` (and **`ScheduledSumObjective`**, which linearly or cosine-ramps term weights over epochs via `StepScalars` to support multi-stage schedules like YOLO26 `ProgLoss`), honors an optional **`sample_weight` (`[N]` float32)** batch role plus optional **`class_weights` (`[C]` float32)** (matching Keras 3 / PyTorch), and passes `Autograd::gradcheck`:

| Objective | JSON `type` | Purpose and formulation |
| --- | --- | --- |
| **Label Smoothing & Soft-Target CE** | `"cross_entropy"` (extended) | Adds `"label_smoothing": 0.1` ($\tilde{y} = (1-\epsilon) y + \epsilon / C$) and accepts either integer `labels` `[N]` or float `soft_labels` `[N, C]` (from MixUp/CutMix). Improves calibration and top-1 generalization. |
| **Soft-Target BCE (`timm` / DeiT-III)** | `"soft_bce"` | Applies numerically stable binary cross-entropy independently across all $C$ class logits against soft targets (`[N, C]` from MixUp/CutMix + label smoothing). Outperforms Soft-CE on ImageNet/ViT/ConvNeXt recipes by not penalizing co-occurring blended classes as mutually exclusive. |
| **Focal Loss** | `"focal"` | $-\alpha_t (1 - p_t)^\gamma \log(p_t)$ over binary, multi-label, or multi-class logits (`alpha`, `gamma`, optional `class_weights`). Focuses capacity on hard, rare examples. |
| **Varifocal Loss (VFL)** | `"varifocal"` | Asymmetric quality-weighted focal loss (Zhang et al., 2021) reading a generic continuous `quality_targets` float role in `[0, 1]` (zero `vision/detect` dependency in `layers/train`). `vision/training` supplies IoU-derived `quality_targets` for dense object detectors. |
| **Logit-Adjusted CE** | `"logit_adjusted_ce"` | Adds $\tau \log(\pi_c)$ class-prior offsets to logits before cross-entropy (Menon et al., 2021) using dataset class priors computed once from the split. Principled long-tail accuracy gain without oversampling artifacts. |
| **R-Drop Consistency** | `"rdrop"` wrapper | Runs two independent stochastic dropout/DropPath forward passes on the same batch and adds $\frac{\alpha}{2} (\mathrm{KL}(p_1 \| p_2) + \mathrm{KL}(p_2 \| p_1))$ via `SumObjective` (Liang et al., 2021), closing the train-eval dropout gap on small and medium datasets. |
| **Cosine Margin (`ArcFace` / `CosFace`)** | `"cosine_margin"` | L2-normalizes embeddings and class prototypes, applies angular (`ArcFace`, $\cos(\theta + m)$) or additive (`CosFace`, $\cos\theta - m$) margin scaled by $s$ before cross-entropy (Deng et al., 2019) for retrieval and open-set recognition. |
| **Noise-Tolerant Losses** | `"symmetric_ce"`, `"generalized_ce"` | Symmetric CE ($\alpha \mathrm{CE}(p, q) + \beta \mathrm{CE}(q, p)$ with clamped $\log q$; Wang et al., 2019) and Generalized CE ($(1 - p_y^q)/q$; Zhang & Sabuncu, 2018). Prevents overfitting to mislabeled real-world training rows. |
| **Online Hard Example Mining (OHEM)** | `"ohem"` wrapper | Wraps any per-sample/per-pixel loss, keeps the top-$k$ fraction of hardest elements via `K_LESS_EQUAL`/`K_SELECT` (thresholded mask, zero gradient through mask) and averages over kept items. |
| **Contrastive: InfoNCE & SigLIP** | `"infonce"`, `"siglip"` | Normalized embedding similarity matrix $S = \tau \cdot \hat{u} \hat{v}^T$ (`"infonce"` uses symmetric row/column cross-entropy; `"siglip"` uses pairwise sigmoid loss with learnable bias $b$, working cleanly at small batch sizes without cross-device gather). |
| **Knowledge Distillation (`GKD` / Self-Distillation)** | `"distillation"` | Combines five modes composable in `SumObjective`: (1) **Logit Divergence** supporting Forward KL (`beta = 0`), **Reverse KL** (`beta = 1`, mode-seeking, preventing hallucination spread), and **Generalized JSD($\beta$)** (Agarwal et al., 2024) over a frozen teacher `EvaluationStep`, live teacher logits, or precomputed `teacher_logits` role (enabling **On-Policy Distillation** when fed live student rollouts); (2) **Feature/Hint Distillation** (MSE or cosine distance on named intermediate ports with optional projection head); (3) **EMA-Teacher Self-Distillation** (DINO / Mean Teacher style, feeding weakly augmented views to the `WeightEMA` shadow model and strongly augmented views to the student, with centering/sharpening); (4) **Gram Anchoring (`DINOv3`; Meta AI, 2025)** minimizing $\|\hat{X}_S \hat{X}_S^\top - \hat{X}_G \hat{X}_G^\top\|_F^2$ on L2-normalized patch features against an earlier stable checkpoint snapshot to prevent dense spatial feature degradation during prolonged ViT training; (5) **Latent Predictive SSL (`I-JEPA`)** minimizing smooth-L1 / cosine distance between a lightweight predictor head's output on masked target patch indices and stop-gradient EMA target-encoder latents (no pixel reconstruction waste). |

The detection and segmentation mechanisms that build on these objectives (`FocalTverskyObjective`, `STAL`, `ProgLoss`, `MAL`, `GO-LSD`) are [VISION](../VISION/BACKBONES_AND_QUALITY.md) phases 7 and 8.

## 3. Quantization-aware training, outlier rotation, PTQ, BitNet b1.58, and pruning

### Quantization-aware training (`FakeQuantLinear`, `FakeQuantConv2d`, `ParetoQ`, `CAGE`)

Built on IR op `K_FAKE_QUANTIZE` ([GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)):

- **Unified 1-to-4-bit QAT (`ParetoQ`; Meta, 2025):** Supports binary (1-bit), ternary (1.58-bit), 2-bit, 3-bit, 4-bit, and 8-bit uniform/symmetric grids ($\hat{x} = s \cdot (\mathrm{clamp}(\mathrm{round}(x / s) + z, q_{\min}, q_{\max}) - z)$) per tensor, per output channel, or per group (size 64 or 128) behind one `FakeQuantOptions` surface.
- **LSQ (`"learn_scale": true`; Esser et al., 2020):** Scale $s$ is a trainable `NN::Parameter` with analytical LSQ gradient normalized by $1 / \sqrt{N_q q_{\max}}$.
- **Curvature-Aware Gradient Estimation (`"cage": true`; Tabesh et al., MLSys 2026):** Keeps `K_FAKE_QUANTIZE` backward in `core/autograd` as pure STE (zero `core/optim` dependency) and applies the curvature-aware correction term inside `core/optim` / `layers/train`, where both the parameter gradient, quantization residual $Q(x) - x$, and Adam's diagonal second-moment statistics ($H \approx \mathrm{diag}(\sqrt{v_t})$) already live, suppressing W4A4 and W3A3 QAT loss spikes without extra Hessian passes.

### Outlier-free rotation and post-training calibration (`Train::QuantizationCalibrator`)

Runs a compiled `EvaluationStep` over a small unlabeled calibration dataset (128 to 1024 samples) and records activation statistics per quantized hook:

- **MinMax / Percentile (99.99%):** Fast symmetric/asymmetric scale fitting for INT8 vision CNNs.
- **SmoothQuant (Xiao et al., 2023):** Migrates activation outlier magnitude into weights via per-channel smoothing factor $s_j = \max(|X_j|)^\alpha / \max(|W_j|)^{1-\alpha}$ before INT8 folding.
- **AWQ (Lin et al., 2024):** Searches per-channel salient-weight scales minimizing output reconstruction error $\|W X - Q(W \cdot \mathrm{diag}(s)) \cdot (\mathrm{diag}(s)^{-1} X)\|_2^2$ for 4-bit weight-only deployment.
- **Incoherence Rotation (`QuaRot` and `SpinQuant`; Ashkboos et al., 2024; Liu et al., ICLR 2025):** Applies fixed Fast Walsh-Hadamard transforms ($H$, backed by `K_HADAMARD` in `GRAPH_CAPABILITIES` phase 9) or calibration-learned orthogonal rotations $R$ optimized on the Stiefel manifold via Cayley updates ($R^{(t+1)} = (I + \frac{\alpha}{2} A)^{-1}(I - \frac{\alpha}{2} A) R^{(t)}$ with skew-symmetric $A = D R^\top - R D^\top$). Residual-stream rotations fold offline into adjacent `Linear` weights (`layers/io`), flattening activation and KV-cache outliers for high-accuracy W4A4 quantization.

### BitNet b1.58 (`NN::TernaryLinear`)

Implements Ma et al. (2024) over FP32 master weights:

- Quantizes weights to $\{-1, 0, +1\}$ via $\tilde{W} = \gamma \cdot \mathrm{clamp}(\mathrm{round}(W / (\gamma + \epsilon)), -1, 1)$ where $\gamma = \mathrm{mean}(|W|)$, using STE in backward and per-token absmax INT8 activation fake-quantization.
- Trains directly on SushiBLAS v0.4.2 today and exports 2-bit packed ternary weights + FP32 per-matrix $\gamma$ scales into `.sushi` for mobile and `SushiEngine` runtimes.

### Structured pruning with distillation recovery (`Train::StructuredPruner`)

- Scores channels/heads by Taylor importance ($|w \cdot \nabla w|$) or L2 weight magnitude over a calibration pass, prunes a target sparsity ratio in one-shot or iterative cubic schedule (Zhu & Gupta, 2018), rebuilds a smaller `ModelSpec` with pruned widths, and runs fine-tuning recovery under `DistillationObjective` from the unpruned teacher.
