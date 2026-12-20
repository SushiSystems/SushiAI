# Modern layers, initialization and calibration

Detail page for [ADAPTATION](README.md) phases 1 to 6. Covers parameter freezing, variance-preserving initialization for deep models, the domain-neutral `layers/nn` primitives and cross-domain calibration. The vision backbones built from these layers are [VISION](../VISION/BACKBONES_AND_QUALITY.md) phase 6.

## 1. Parameter freezing (`modules/layers/nn/include/SushiAI/nn/module.hpp`)

- Add `bool trainable_ = true`, `bool is_trainable() const noexcept`, and `void set_trainable(bool trainable) noexcept` to `NN::Parameter`.
- Inside `Parameter::declare_described()`: when `trainable_` is false, emit the graph leaf with `Lifetime::Parameter` and `requires_grad = false` (instead of `true`). `Graph::finalise()` already propagates `requires_grad` forward and skips backward emission for every subgraph whose inputs all have `requires_grad == false` (`graph/ir.hpp:181-185`).
- `Train::list_parameters()` copies `parameter.is_trainable()` onto `ParameterBinding::trainable`.
- `pair_with_gradients()` in `modules/layers/train/source/trainer.cpp` skips entries where `binding.trainable == false` instead of failing with `InvalidDescription`, while still failing if any trainable parameter receives no gradient.
- `NN::apply_freeze_rules(ModelGraph& model, SushiRuntime::span<const FreezeRule> rules, std::int32_t current_epoch)` runs before tracing so `train.json` supports both permanent freezing (`"freeze": ["backbone.", "embed"]`) and **Gradual Unfreezing** (`{"match": "backbone.*", "until_epoch": 5, "unfreeze_warmup_steps": 500}`), switching frozen `BatchNorm2d` layers into evaluation-stats mode when `"freeze_batchnorm": true`. When an unfreeze boundary epoch is reached, `Trainer` unfreezes the matching parameters, retraces and recompiles the step once (recording a clean phase transition), preserves existing optimizer momentum for already-trainable slots, and applies a short linear LR warmup on the newly unfrozen group so pretrained features are not shocked.

## 2. Initialization schemes (`modules/layers/nn/include/SushiAI/nn/init.hpp`)

Extend `NN::ParameterInit::Kind` and `NN::InitPolicy` to prevent variance blowup in deep transformers, residual ConvNets, and imbalanced classifiers:

1. **`TruncatedNormal`:** Draws from $\mathcal{N}(0, \sigma^2)$ truncated to $[-2\sigma, 2\sigma]$ using deterministic Philox rejection sampling (standard for ViT, ConvNeXt, BERT, Swin).
2. **`Orthogonal`:** Draws a Gaussian matrix and applies host-side QR factorization (Householder reflections, deterministic) scaled by gain $g$ (Saxe et al., 2014) for deep linear, recurrent, and projection layers.
3. **`ResidualProjection` scaling:** Residual output projections (`attn.proj`, `ff.project`, final conv of a residual block) declare `ParameterRole::ResidualOutput` (or `InitPolicy::residual_depth = L`), scaling their standard deviation by $1 / \sqrt{2 L}$ so residual-stream variance stays $O(1)$ at initialization across 12 to 64+ layers.
4. **`ZeroResidualNorm`:** Optional policy setting the `gamma` (`ParameterRole::Scale`) of the last normalization inside every residual branch to `0.0`, initializing every residual block as an exact identity map at step 0 (Goyal et al., 2017).
5. **`PriorProbabilityBias`:** Generic classification bias initializer $b = -\log((1 - \pi) / \pi)$ (typical $\pi = 0.01$) for imbalanced binary, multi-label, and focal classification heads, generalizing YOLO's detection bias init to all domains.
6. **`MuPInit` (Yang et al., 2022):** Paired with `Train::MuPAssigner` ([TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md](../TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md)): scales hidden-weight standard deviation by $1 / \sqrt{d_{\text{in}}}$, input embeddings by $O(1)$, and final readout projections to zero so activations remain $\Theta(1)$ across model widths.

## 3. Domain-neutral modern layers (`modules/layers/nn`)

Because `vision` and `language` are disjoint domain tiers (`cmake/SushiAILayers.cmake`), every layer shared by Vision Transformers, ConvNeXt, detectors, and LLMs lives in `modules/layers/nn` and registers in `NN::register_layers()`:

| Layer | JSON `type` | Structure and IR lowering |
| --- | --- | --- |
| `NN::RMSNorm` | `"rmsnorm"` | $y = \gamma \cdot x / \sqrt{\mathrm{mean}(x^2) + \epsilon}$ over the last axis (`weight` with `ParameterRole::Scale`, no bias). Composes from `K_MUL`, `K_SUM_ALONG`, `K_SQRT`, `K_BROADCAST_DIV`, `K_BROADCAST_MUL`; switches to fused `K_FUSED_RMS_NORM` in [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md) phase 12 without changing its public header. |
| `NN::DyT` | `"dyt"` | Dynamic Tanh (Zhu et al., CVPR 2025): $y = \gamma \cdot \tanh(\alpha \cdot x) + \beta$ with learnable scalar $\alpha$ (initialized to `0.5`) and per-channel affine `gamma`/`beta` (`ParameterRole::Scale`/`Bias`). Drop-in replacement for `LayerNorm`/`RMSNorm` with zero reduction passes (pure elementwise `K_MUL`, `K_TANH`, `K_BROADCAST_MUL`, `K_BIAS_ADD`). |
| `NN::GroupNorm` | `"groupnorm"` | Splits channel axis $C$ of `[N, H, W, C]` (or `[N, ..., C]`) into `[..., G, C/G]`, normalizes per `(sample, group)`, applies affine `gamma`/`beta`. Independent of batch size, required for small micro-batch detection, segmentation, and diffusion decoders. |
| `NN::LayerScale` | `"layerscale"` | Per-channel learnable multiplier `gamma` initialized to `init_value` (default $10^{-5}$, `ParameterRole::Scale`, no weight decay). Stabilizes deep ViTs and ConvNeXt blocks. |
| `NN::DropPath` | `"droppath"` | Stochastic Depth: drops entire sample paths `[N, 1, ..., 1]` with probability $p$ (supporting linear depth-scaled schedules $p_l = p_{\max} \cdot l / (L - 1)$), rescaling survivors by $1 / (1 - p)$ during training and acting as identity in evaluation. Lowered on existing IR ops with zero new op: declares an all-ones tensor of shape `[N, 1, ..., 1]` (only `N` elements), applies `K_DROPOUT(ones, p)` keyed by `(site_seed, run_count)` (which draws `N` Bernoulli bits and scales by $1 / (1 - p)$), and multiplies via `K_BROADCAST_MUL(x, mask)`. |
| `NN::ManifoldHyperConnection` | `"mhc"` | Manifold-Constrained Hyper-Connections (DeepSeek, 2025/2026): maintains $n$ parallel residual streams ($n = 4$ default) and computes $x_{l+1} = H_{\text{res}} x_l + H_{\text{post}}^\top F(H_{\text{pre}} x_l)$, projecting $H_{\text{res}} = \mathcal{SK}_K(\exp(P))$ onto the Birkhoff polytope of doubly stochastic matrices via $K$ (default 20) Sinkhorn-Knopp row/column normalizations so identity-mapping stability holds at arbitrary depth. Shared by deep ViTs and LLMs. |
| `NN::AttentionResidual` | `"attn_res"` | Depth-wise Attention Residuals (`AttnRes` / Multi-Head `MHAR`, 2026): replaces fixed uniform skip sums over prior block outputs with learned query-dependent softmax weights across preceding block checkpoints (optionally split into $H$ channel subspace heads), countering Pre-Norm depth dilution. |
| `NN::ConvTranspose2d` | `"conv_transpose2d"` | Strided transposed convolution built from existing `K_MATMUL` + `K_COL2IM` + optional `K_BIAS_ADD` (both ops already exist in `core/ops`). |
| `NN::Conv2d` Weight Standardization | `"weight_standardization": true` on `"conv2d"` | Normalizes each output filter over its fan-in dims ($\hat{W}_o = (W_o - \mu_o) / (\sigma_o + \epsilon)$; Qiao et al., 2019) inside the traced graph before `K_MATMUL`. Paired with `GroupNorm` and `AGC`, matches or beats BatchNorm on micro-batches of 1 to 4 images. |
| `NN::GatedFeedForward` | `"gated_ffn"` | `down(act(gate(x)) * up(x))` with `activation` in `{"silu", "gelu"}` (`SwiGLU` / `GeGLU`), optional `use_bias = false`, supporting both 2D/3D sequences and 4D spatial maps. |
| `NN::RotaryTurn` | `"rotary_turn"` (helper + node) | Domain-neutral pair rotation over channel halves using precomputed cosine/sine host tables (`Trace::host_table`), supporting both 1D positions (used by `language/blocks`) and 2D `(y, x)` split-channel positions (used by `vision/blocks`). Eliminates cross-domain includes between `vision` and `language`. |
| `NN::AdditiveUniformNoise` | `"uniform_noise"` | Training-only uniform noise $U(-\alpha / \sqrt{T \cdot D}, +\alpha / \sqrt{T \cdot D})$ added to embeddings (NEFTune; Jain et al., 2024), backed by `K_RANDOM_UNIFORM` ([GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)) and acting as identity in evaluation. |

## 4. Cross-domain calibration

### Cross-domain calibration (`modules/layers/train`)

Move the existing `fit_temperature()`, `mean_negative_log_likelihood()`, and `expected_calibration_error()` implementations from `modules/language/training/include/SushiAI/language/training/{temperature_scaling,calibration_error}.hpp` (which depend only on `SushiRuntime::span` and `SushiAI/failure/result.hpp`) into `modules/layers/train/include/SushiAI/train/calibration.hpp`, keeping forwarding aliases in `language/training` so no existing caller breaks (`api-stability`). Add `brier_score()` alongside ECE, and allow `IO::save_checkpoint` to persist an optional fitted `calibration.temperature` metadata field inside `.sushi` so inference applies calibrated probabilities automatically.
