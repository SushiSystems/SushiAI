# Modern layers, initialization and calibration

Detail page for [ADAPTATION](README.md) phases 1 to 5. Covers parameter freezing, variance-preserving initialization for deep models, the domain-neutral `layers/nn` primitives and cross-domain calibration. The vision backbones built from these layers are [VISION](../VISION/BACKBONES_AND_QUALITY.md) phase 6.

## 1. Parameter freezing (`modules/layers/nn/include/SushiAI/nn/module.hpp`)

- Add `bool trainable_ = true`, `bool is_trainable() const noexcept`, and `void set_trainable(bool trainable) noexcept` to `NN::Parameter`.
- Inside `Parameter::declare_described()`: when `trainable_` is false, emit the graph leaf with `Lifetime::Parameter` and `requires_grad = false` (instead of `true`). `Graph::finalise()` already propagates `requires_grad` forward and skips backward emission for every subgraph whose inputs all have `requires_grad == false` (`graph/ir.hpp:181-185`).
- `Train::list_parameters()` copies `parameter.is_trainable()` onto `ParameterBinding::trainable`.
- `pair_with_gradients()` in `modules/layers/train/source/trainer.cpp` skips entries where `binding.trainable == false` instead of failing with `InvalidDescription`, while still failing if any trainable parameter receives no gradient.
- The training file's `"freeze"` list takes whole-name `*` patterns (`"backbone.*"`) and objects `{"match": "backbone.*", "until_epoch": 5, "unfreeze_warmup_steps": 500}`. A parameter is frozen while any matching rule has no `until_epoch` or the epoch index is below it. `Train::read_freeze_rules` and `Train::apply_freeze_rules` live in `layers/train`, because the patterns are `Optim`'s and `layers/nn` may not depend on `optim`.
- `"freeze_batchnorm": true` makes the training trace run a wholly frozen batch norm over its running statistics, without updating them.
- A thaw rebuilds the step: `RunBuild` carries weights, optimizer state and keeper state by name (`Train::CarriedRunState`) into a setup traced under the new rules, so each phase compiles once and already-trained slots keep their momentum. A thawed slot's group warms its rate linearly (`ParameterGroup::warmup_from_step`, `warmup_steps`) from the update count of its thaw epoch, which a resume recomputes; a resume reads the checkpoint's position first and loads into the step that wrote it. A cluster run and an objective with a run of its own refuse a thaw inside the run.

## 2. Initialization schemes (`modules/layers/nn/include/SushiAI/nn/init.hpp`)

Extend `NN::ParameterInit::Kind` and `NN::InitPolicy` to prevent variance blowup in deep transformers, residual ConvNets, and imbalanced classifiers:

1. **`TruncatedNormal`:** Draws from $\mathcal{N}(0, \sigma^2)$ truncated to $[-2\sigma, 2\sigma]$ using deterministic Philox rejection sampling (standard for ViT, ConvNeXt, BERT, Swin).
2. **`Orthogonal`:** Draws a Gaussian matrix and applies host-side QR factorization (Householder reflections, deterministic) scaled by gain $g$ (Saxe et al., 2014) for deep linear, recurrent, and projection layers.
3. **Residual projection scaling:** With `InitPolicy::residual_depth = L` above 0, a fill marked `ParameterInit::residual_output` has its deviation multiplied by $1 / \sqrt{2 L}$, so the residual stream keeps $O(1)$ variance across 12 to 64+ layers. The block that adds a branch to its input states the mark on what ends the branch, through the layer's `weight_init`: `attn.proj` and `ff.project` of the transformer blocks, the closing convolution of `Bottleneck`, `SPPF` and `PSABlock`. A model file's `add` rows mark nothing.
4. **Zero residual norm:** With `InitPolicy::zero_residual_norm`, the gamma that `ParameterInit::residual_branch_scale` marks starts at `0.0`, so the block starts as the identity (Goyal et al., 2017). Only a branch that ends in a normalisation has one; a pre-norm transformer block has none.
5. **`PriorProbabilityBias`:** Generic classification bias initializer $b = -\log((1 - \pi) / \pi)$ (typical $\pi = 0.01$) for imbalanced binary, multi-label, and focal classification heads, generalizing YOLO's detection bias init to all domains.

A training file states the policy as `initialization`, an object of the keys `NN::read_init_policy` accepts. `start_state` reads it on every start and hands it to `NN::initialize` when neither `weights` nor `resume` supplies the values. The initialiser's stream has the policy's own seed, which no key sets, so every run of one file starts from the same weights whatever its `seed`.

## 3. Domain-neutral modern layers (`modules/layers/nn`)

Because `vision` and `language` are disjoint domain tiers (`cmake/SushiAILayers.cmake`), every layer shared by Vision Transformers, ConvNeXt, detectors, and LLMs lives in `modules/layers/nn` and registers in `NN::register_layers()`:

| Layer | JSON `type` | Structure and IR lowering |
| --- | --- | --- |
| `NN::RMSNorm` | `"rmsnorm"` | $y = \gamma \cdot x / \sqrt{\mathrm{mean}(x^2) + \epsilon}$ over the last axis (`weight` with `ParameterRole::Scale`, no bias). Composes from `K_MUL`, `K_SUM_ALONG`, `K_SQRT`, `K_BROADCAST_DIV`, `K_BROADCAST_MUL`; switches to fused `K_FUSED_RMS_NORM` in [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md) phase 10 without changing its public header. |
| `NN::GroupNorm` | `"groupnorm"` | Splits channel axis $C$ of `[N, H, W, C]` (or `[N, ..., C]`) into `[..., G, C/G]`, normalizes per `(sample, group)`, applies affine `gamma`/`beta`. Independent of batch size, required for small micro-batch detection, segmentation, and diffusion decoders. |
| `NN::LayerScale` | `"layerscale"` | Per-channel learnable multiplier `gamma` initialized to `init_value` (default $10^{-5}$, `ParameterRole::Scale`, no weight decay). Stabilizes deep ViTs and ConvNeXt blocks. |
| `NN::DropPath` | `"droppath"` | Stochastic Depth: drops entire sample paths `[N, 1, ..., 1]` with probability $p$ (supporting linear depth-scaled schedules $p_l = p_{\max} \cdot l / (L - 1)$), rescaling survivors by $1 / (1 - p)$ during training and acting as identity in evaluation. Lowered on existing IR ops with zero new op: declares an all-ones tensor of shape `[N, 1, ..., 1]` (only `N` elements), applies `K_DROPOUT(ones, p)` keyed by `(site_seed, run_count)` (which draws `N` Bernoulli bits and scales by $1 / (1 - p)$), and multiplies via `K_BROADCAST_MUL(x, mask)`. A depth schedule is stated row by row. |
| `NN::ConvTranspose2d` | `"conv_transpose2d"` | Strided transposed convolution built from existing `K_MATMUL` + `K_COL2IM` + optional `K_BIAS_ADD` (both ops already exist in `core/ops`). |
| `NN::Conv2d` Weight Standardization | `"weight_standardization": true` on `"conv2d"` | Normalizes each output filter over its fan-in dims ($\hat{W}_o = (W_o - \mu_o) / (\sigma_o + \epsilon)$; Qiao et al., 2019) inside the traced graph before `K_MATMUL`, with $\epsilon = 10^{-5}$ added to the variance under the root; a standardised convolution is never folded with a batch normalisation. Paired with `GroupNorm` and `AGC`, matches or beats BatchNorm on micro-batches of 1 to 4 images. |
| `NN::GatedFeedForward` | `"gated_ffn"` | `down(act(gate(x)) * up(x))` with `activation` in `{"silu", "gelu"}` (`SwiGLU` / `GeGLU`), optional `use_bias = false`, supporting both 2D/3D sequences and 4D spatial maps. |
| `NN::RotaryTurn` | `"rotary_turn"` (helper + node) | Domain-neutral pair rotation over channel halves using precomputed cosine/sine host tables (`Trace::host_table`), supporting both 1D positions (used by `language/blocks`) and 2D `(y, x)` split-channel positions (used by `vision/blocks`). Eliminates cross-domain includes between `vision` and `language`. A rank-3 value is a sequence and a rank-4 value a map, whose first half of pairs turns by y. |

## 4. Cross-domain calibration

`train/calibration.hpp` holds `fit_temperature`, `mean_negative_log_likelihood`,
`expected_calibration_error` and `brier_score`. The two headers of `language/training` are
deprecated names for the first three, and the decision models call `Train::` directly.

A classifier's temperature belongs to its weights, so it lives in the `.sushi` file: format
version 3 adds annotations, named float64 values beside the model state, and
`calibration.temperature` is one. It is not a parameter, so a strict load neither needs nor applies
it. `IO::annotate_checkpoint` writes a copy of a checkpoint with new annotations without an engine,
and `save_checkpoint` writes none: a temperature is fitted on held-out data after the weights are
final, and further training would make it wrong. `sushiai inference` reports a classifier's
log-likelihood, calibration error and Brier score at the stored temperature, and
`--calibrate <out.sushi>` fits one on the data given and writes it. The decision models keep their
two temperatures in the `task` object of their model file, which `calibrate_decision_model` writes.

Phases 6 and 12 keep adapters and quantisation step sizes as model-state records, so they need no
further format change for them.
