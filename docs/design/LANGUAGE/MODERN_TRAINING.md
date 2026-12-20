# Modern transformer training, text augmentation, and alignment

Companion to [README.md](README.md) (phases 8 to 24). Covers composable modern transformer blocks,
auxiliary-loss-free mixture of experts, multi-token prediction, language data augmentation, and
post-training preference and verifiable-reward alignment.

Execution ruling (2026-12-19): the owner selected inline execution for phases 8 to 11 and
delegated block composition, dataset role schemas, and rollout interface boundaries to the engineer.

## Why the current language stack falls behind modern recipes

Phases 1 to 7 established a GPT-2-style decoder (`LayerNorm`, MHA, GELU `FeedForward`, optional
learned or standard RoPE, fixed-stride `TokenDataset`, and dense `MoEFeedForward` with squared-CV
auxiliary balance loss). Modern LLM training (Llama 3, Gemma 2/3, Qwen 2.5/3, DeepSeek-V3) relies
on four capabilities that are missing:

1. **Architecture quality, residual streams, and stability**: `RMSNorm` and normalization-free `DyT`, Grouped-Query Attention (GQA/MQA), Multi-Head Latent Attention (`MLA`) for 5x to 10x KV-cache compression, **Gated Attention** (Qwen, NeurIPS 2025) to eliminate attention sinks, `QK-Norm`, Value Residuals (`ResFormer`), Sliding-Window Attention, Logit Soft-Capping, `SwiGLU`/`GeGLU`, YaRN/NTK RoPE context extension (backlog B-85), and multi-stream `mHC` / `AttnRes` residuals.
2. **Higher-efficiency scaling**: Auxiliary-Loss-Free MoE load balancing (DeepSeek-V3) with Shared Experts and Router Z-Loss, plus Multi-Token Prediction (MTP) auxiliary heads for denser supervision per token.
3. **Training-data utilisation and regularisation**: Document Sequence Packing with block-diagonal attention masks (zero wasted padding, zero cross-document leakage), Fill-in-the-Middle (FIM), MLM/Span Corruption collators for encoders, SFT prompt-masked instruction datasets, preference datasets, BPE-Dropout, NEFTune, and corpus deduplication audits.
4. **Post-training alignment and RLVR (2025–2026)**: Label smoothing and softmax Z-Loss in `NextTokenObjective`, reference-free and reference-based preference optimization (`ORPO`, `SimPO`, `DPO`), **On-Policy Distillation (`GKD`)** with Reverse-KL / Generalized JSD, and a full verifiable-reward RL suite (**`GRPO`**, **`Dr. GRPO`**, **`DAPO`**, **`GSPO`**, **`CISPO`**) with entropy-collapse guards.

## Phases 8 and 12 to 16: composable TransformerBlock (`modules/language/blocks`)

Instead of duplicating `TransformerBlock` for every family (GPT-2, Llama, Gemma, Qwen), these phases
extend `TransformerBlock` and `CausalSelfAttention` to compose pluggable primitives drawn from
`modules/layers/nn` (see [ADAPTATION/MODERN_LAYERS_AND_INIT.md](../ADAPTATION/MODERN_LAYERS_AND_INIT.md)).

### Configuration fields in `model.json`

| Attribute | Options (default) | Behaviour |
| --- | --- | --- |
| `norm` | `"layer_norm"` (default), `"rms_norm"`, `"dyt"` | Selects `NN::LayerNorm`, `NN::RMSNorm`, or normalization-free `NN::DyT` for `norm1` and `norm2` (plus optional post-norm arms `post_norm1`/`post_norm2` for Gemma-style sandwich norms). |
| `attn_type` | `"gqa"` (default), `"mla"` | `"gqa"` covers MHA/GQA/MQA via `kv_heads`. `"mla"` (Multi-Head Latent Attention; DeepSeek-V2/V3) compresses KV into a shared low-rank latent $c_{KV} = W_{DKV} x$ (`kv_lora_rank`) plus a decoupled rotary key $k^R$, storing only `[c_KV, k^R]` in the KV cache (cutting cache VRAM 5x to 10x on 6 to 12 GB GPUs). |
| `kv_heads` | integer dividing `heads` (default `heads`) | `kv_heads == heads` is MHA, `1 < kv_heads < heads` is GQA, `kv_heads == 1` is MQA. Keys and values project to `kv_heads * head_dim` and repeat across query groups inside attention (and store only `kv_heads` in the KV cache). |
| `attn_gate` | `false` (default) or `true` | **Gated Attention** (Qwen, NeurIPS 2025): multiplies SDPA output head-wise by a query-dependent sigmoid gate, $\sigma(Q W_g) \odot \mathrm{SDPA}(Q, K, V)$. Adds query-dependent sparsity, eliminates attention sinks, and stabilizes long-context training with zero new IR ops. |
| `qk_norm` | `false` (default) or `true` | Applies per-head `NN::RMSNorm` to projected queries and keys before rotary rotation, bounding attention logits without constraining layer depth. |
| `value_residual` | `false` (default) or `true` | **Value Residual** (`ResFormer`): mixes layer-0 attention values $V_0$ into deeper layers via a learnable per-layer gate $V_l \leftarrow (1 - \lambda_l) V_l + \lambda_l V_0$, preserving fine token identity across deep stacks. |
| `window_size` | `0` (full context, default) or positive `W` | Restricts causal attention mask to keys within `[t - W + 1, t]` (Sliding Window Attention). Alternating local/global layers are expressed per block in `model.json`. |
| `attn_logit_cap` / `final_logit_cap` | `0.0` (disabled) or positive `c` | Applies `c * tanh(scores / c)` before attention softmax (Gemma 2) and optionally on output logits before cross-entropy. |
| `ffn` | `"gelu"` (default), `"swiglu"`, `"geglu"` | Selects classic `FeedForward` or `NN::GatedFeedForward` (shared with vision). |
| `positions` | `"learned"`, `"rotary"`, `"yarn"` | Delegates rotary rotation to `NN::RotaryTurn` with YaRN wavelength-dependent frequency ramp and attention temperature scaling (closing B-85). |
| `residual` | `"add"` (default), `"mhc"`, `"attn_res"` | Standard additive skip, `NN::ManifoldHyperConnection` (`mHC`, Sinkhorn doubly stochastic multi-stream mixing), or `NN::AttentionResidual` (`AttnRes` / `MHAR`). |
| `layer_scale` / `drop_path` | `0.0` (disabled) | Optional `NN::LayerScale` and `NN::DropPath` around residual branches. |
| `checkpoint` | `false` (default) or `true` | Wraps `forward()` in `NN::Trace::begin_checkpoint_segment` / `end_checkpoint_segment` (see [GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)). |

Existing `model.json` files omit every new key and construct the exact GPT-2 block byte-for-byte.

The keys by phase: `norm`, `ffn`, `layer_scale` and `drop_path` are phase 8; `kv_heads`, `qk_norm`,
`window_size`, the two logit caps, `attn_gate` and `value_residual` are phase 12; `positions` is
phase 13; `attn_type` `"mla"` is phase 14; `residual` and `checkpoint` are phase 15.

### QK-Clip (phase 16)

**QK-Clip (`MuonClip`, Moonshot AI / Kimi K2, 2025):** Optional stability recorder (`"qk_clip_tau": 100.0`) attached in `after_update`. Attention nodes expose per-head maximum pre-softmax logit $S_{\max}^h$ via an optional telemetry reduction; when $S_{\max}^h > \tau$, QK-Clip computes $\gamma_h = \min(1, \tau / S_{\max}^h)$ and rescales head $h$'s query/key projection weight rows ($\sqrt{\gamma_h}$ on $W_q$ and $W_k$ for MHA/GQA, or $\sqrt{\gamma_h}$ on unshared $q^C, k^C$ and $\gamma_h$ on $q^R$ while leaving shared $k^R$ untouched for MLA). Prevents attention logit blow-up across long Muon runs without distorting other layers. Because QK-Clip binds attention weight slots by name/role, the slot-binding helper lives in `layers/train` while the scaling kernel lives in `core/optim` + `core/device_kernels` (zero upward includes).

### GQA incremental cache invariant

When `kv_heads < heads`, `CausalSelfAttention::forward_incremental` allocates KV cache leaves of
shape `[1, kv_heads, T, head_dim]` (reducing cache VRAM by `heads / kv_heads`). Query heads repeat
K/V groups by reshape/broadcast views before `K_SDPA` or score matmul.

## Phases 9 and 17: modern MoE and multi-token prediction (`modules/language/blocks`)

### Auxiliary-loss-free MoE and shared experts

The current `MoEFeedForward` uses a squared-CV auxiliary balance loss (`ExpertBalanceObjective`),
which creates gradient interference between routing balance and token prediction. Phase 9 adds:

1. **Aux-Loss-Free bias balancing (Wang et al. / DeepSeek-V3)**:
   - Router stores a non-differentiable buffer `router_bias` of shape `[E]` (registered as a model
     buffer, not a gradient-updated parameter).
   - Routing top-k selection runs on `sigmoid(router_logits) + router_bias`, while the actual expert
     combination weights read only `sigmoid(router_logits)` (normalized across the selected top-k
     experts).
   - After each step, an `after_replay()` hook (recorded via `BufferUpdateRecorder` or a lightweight
     post-step hook) compares each expert's observed token fraction `usage[e]` against `1 / E` and
     updates `router_bias[e] += gamma * sign(1 / E - usage[e])` (typical `gamma = 1e-3`).
   - Result: zero auxiliary gradient conflict while maintaining balanced expert utilisation.
2. **Shared experts**: Optional `shared_experts` count (`0` default). Always-active `NN::GatedFeedForward`
   branches run in parallel with the routed experts and sum into the block output, isolating common
   knowledge so routed experts specialize.
3. **Router Z-Loss**: Optional `router_z_loss` scalar port (`mean(logsumexp(router_logits)^2)`)
   exposed alongside `balance` and `usage` for training stability under half precision.
4. **Grouped-GEMM seam**: `MoEFeedForward` continues to run on the stacked dense path until
   SushiBLAS ships sparse grouped GEMM (`GRAPH_CAPABILITIES` phase 16), at which point only the
   internal dispatch helper inside `moe_feed_forward.cpp` swaps without changing checkpoint tensor
   shapes or public headers.

### Multi-Token Prediction (MTP)

`Language::Blocks::MultiTokenHead` predicts `D` future tokens simultaneously (`t+1, ..., t+D`,
typically `D = 2` or `4`) using sequential lightweight projection modules (each taking the
concatenation of the previous hidden state and the shifted token embedding, normalized via
`RMSNorm` and passed through one transformer block sharing the tied `LanguageHead` weight matrix).

- Training: `NextTokenObjective` computes the main `t+1` loss plus weighted auxiliary losses
  `lambda_mtp / (D - 1) * sum_{k=2..D} CE(logits_k, targets_{t+k})`.
- Inference: MTP heads can be dropped completely at export (zero latency cost) or later reused for
  speculative draft generation in `language/generation`.

## Phases 10 and 18 to 21: language data and text augmentation (`modules/language/datasets`, `modules/language/text`)

| Feature | Module | Design and roles |
| --- | --- | --- |
| `PackedTokenDataset` | `language/datasets` | Concatenates variable-length tokenized documents separated by EOT tokens into full `[T]` windows with zero wasted padding. Emits roles `inputs` (`[N, T]` int32), `labels` (`[N, T]` int32), `document_ids` (`[N, T]` int32), and `position_ids` (`[N, T]` int32 resetting to 0 at every EOT). `CausalSelfAttention` builds a block-diagonal causal mask `keep(i, j) = (j <= i) && (doc_id[i] == doc_id[j])` so zero gradient or attention leaks across packed documents. |
| `FIMTransform` | `language/datasets` | Fill-in-the-Middle dataset wrapper for code and structured text. Splits documents with probability `p_fim` into `(prefix, middle, suffix)` and reorders as PSM (`<PRE> prefix <SUF> suffix <MID> middle <EOT>`) or SPM using deterministic `(seed, epoch, index)` draws. |
| `MaskedLMCollator` and `SpanCorruptionCollator` | `language/datasets` | Supports Phase 6 decision-model encoder pretraining: BERT-style 15% token masking (80% `<MASK>`, 10% random token, 10% unchanged) and T5-style Poisson span masking (`mean_span = 3`). Emits `inputs` and `labels` (with `-100` ignore index on unmasked tokens). |
| `InstructionDataset` (SFT) | `language/datasets` | Reads JSONL prompt/response pairs (`{"prompt": ..., "response": ...}` or multi-turn message arrays), packs or pads to `[T]`, and writes `-100` (`ignore_index`) into `labels` for every prompt token so gradients flow strictly from assistant response tokens. |
| `PreferenceDataset` | `language/datasets` | Reads JSONL triples (`prompt`, `chosen`, `rejected`) and emits batch roles `chosen_inputs`, `chosen_labels` (prompt masked to `-100`), `rejected_inputs`, `rejected_labels` (prompt masked to `-100`). |
| `BPE-Dropout` | `language/text` | Optional stochastic merge suppression inside `StreamEncoder::encode_dropout(text, p_drop, rng)` (Provilkov et al.): at each merge candidate step, drops the merge with probability `p_drop` (typically `0.1`). Improves subword generalization and typo tolerance while guaranteeing exact UTF-8 round-trip decoding. |
| `NEFTune` | `layers/nn` + `language/blocks` | Optional training-only uniform noise added to token embeddings after lookup, scaled by `alpha / sqrt(T * D)` (Jain et al., typical `alpha = 5.0`), implemented via `NN::AdditiveUniformNoise` backed by `K_RANDOM_UNIFORM` ([GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)) and disabled during evaluation. Improves instruction-following quality with near-zero overhead. |
| `CorpusAudit` | `language/datasets` | Pre-training and SFT corpus hygiene check reporting exact document duplicates, MinHash/n-gram near-duplicates, train/validation contamination overlap, and token-length percentiles before starting a run. |

## Phases 11 and 22 to 24: post-training alignment (`modules/language/training`)

### `NextTokenObjective` extensions

- **`ignore_index` (default `-100`) and optional `token_weights` (`[N, T]` float32 role):** Masked
  positions write weight `0.0` into the per-token loss weight leaf (already supported by the
  row-gather loss pattern) and divide only by the sum of active weights. When `InstructionDataset`
  supplies optional `token_weights` (e.g. weighting structural JSON/SQL/tool-call syntax tokens
  higher than prose filler, matching TRL / Unsloth practice), `NextTokenObjective` multiplies the
  mask by `token_weights` directly.
- **Dynamic Fine-Tuning (`"dft": true`; arXiv:2508.05629, ICLR 2026):** Rectifies standard SFT's
  implicit $1 / p_\theta(y_t \mid y_{<t})$ inverse-probability gradient distortion by multiplying
  each active token's negative log-likelihood by its own stop-gradient probability:
  $$\mathcal{L}_{\text{DFT}} = -\frac{\sum_t w_t \, \mathrm{sg}\!\left(p_\theta(y_t \mid y_{<t})\right) \log p_\theta(y_t \mid y_{<t})}{\sum_t w_t}$$
  Requires two extra graph nodes (`K_EXP` + stop-gradient `K_MUL`), preserves full determinism, and
  improves out-of-distribution generalization on code and reasoning SFT.
- **Label smoothing (`epsilon`):** Adds `epsilon * (-mean_v(log_softmax(logits)))` on valid
  positions without materializing a `[N, T, V]` one-hot tensor.
- **Softmax Z-Loss (`z_loss_weight`, typical `1e-4`):** Penalizes `mean(logsumexp(logits)^2)` on
  valid positions to keep output logits bounded during long runs and mixed-precision training.

### Preference alignment objectives (`ORPO`, `SimPO`, `DPO`)

All three objectives live in `modules/language/training`, implement `Train::Objective`, consume
`PreferenceDataset` roles, and compute length-normalized sequence log-probabilities over unmasked
response tokens (`labels != ignore_index`):

$$\bar{\ell}_\theta(y \mid x) = \frac{1}{|y|} \sum_{t \in y} \log \pi_\theta(y_t \mid x, y_{<t})$$

| Objective | Reference model needed? | Loss formulation | Use case |
| --- | --- | --- | --- |
| `ORPOObjective` | No | $\mathcal{L}_{\text{SFT}}(y_w) - \lambda \log \sigma\!\left(\log \frac{\text{odds}_\theta(y_w)}{\text{odds}_\theta(y_l)}\right)$ where $\text{odds} = \frac{p}{1 - p}$ from geometric mean probability $\exp(\bar{\ell}_\theta)$ | Single-stage SFT + alignment on single-GPU 6-12 GB hardware (no extra reference VRAM). |
| `SimPOObjective` | No | $-\log \sigma\!\left(\beta (\bar{\ell}_\theta(y_w) - \bar{\ell}_\theta(y_l)) - \gamma\right)$ | Reference-free alignment with explicit target reward margin $\gamma$ and length normalization. |
| `DPOObjective` | Yes (frozen reference log-probs) | $-\log \sigma\!\left(\beta \left[(\ell_\theta(y_w) - \ell_{\text{ref}}(y_w)) - (\ell_\theta(y_l) - \ell_{\text{ref}}(y_l))\right]\right)$ | Classic KL-regularized preference tuning. To avoid holding two models on a 12 GB GPU simultaneously, `DPOObjective` supports precomputed scalar reference log-prob roles (`ref_chosen_logp`, `ref_rejected_logp`) computed in one offline pass over the dataset, as well as live frozen-reference evaluation when VRAM permits. |

### Verifiable-reward RLVR (`GRPO`, `Dr. GRPO`, `DAPO`, `GSPO`, `CISPO`) and On-Policy Distillation (`GKD`)

`modules/language/training/CMakeLists.txt` depends on `config`, `data`, `failure`, `graph`, `nn`,
and `train`. It does **not** depend on `modules/language/generation`. Keeping those two modules
decoupled prevents a dependency tangle and lets every policy-gradient loss be gradient-checked
independently of autoregressive decoding.

```cpp
namespace SushiAI::Language::Training
{
    /** @brief Scores a sampled completion against a prompt and reference answer. */
    class RewardVerifier
    {
        public:
            virtual ~RewardVerifier() = default;
            [[nodiscard]] virtual Result<float> score(
                SushiRuntime::span<const std::int32_t> prompt_tokens,
                SushiRuntime::span<const std::int32_t> completion_tokens,
                std::string_view expected_answer) const noexcept = 0;
    };
}
```
*Source: not compiled*

- **`GroupPolicyObjective` (`language/training`, registered as `"grpo"`, `"dapo"`, `"gspo"`, `"cispo"`):**
  Pure `Train::Objective` consuming pre-sampled batch roles `tokens` (`[G, T]` int32),
  `response_mask` (`[G, T]` float32), `old_log_probs` (`[G, T]` float32), optional `ref_log_probs`
  (`[G, T]` float32), and group-relative scalar `advantages`. Four selectable policy-ratio variants
  share one objective skeleton and optional Schulman k3 KL penalty (`beta * (exp(ref - cur) - (ref - cur) - 1)`):
  1. **`GRPO` / `Dr. GRPO` (Shao et al., 2024; Liu et al., 2025):** Token-level ratio $r_{i,t} = \exp(\ell_{i,t} - \ell^{\text{old}}_{i,t})$ with optional `"normalize_std": false` and fixed `max_completion_tokens` denominator (`Dr. GRPO`) to remove length bias toward verbose wrong answers.
  2. **`DAPO` (ByteDance, 2025):** Decoupled asymmetric **Clip-Higher** (`clip(r_{i,t}, 1 - eps_low, 1 + eps_high)`, default `eps_low = 0.2, eps_high = 0.28`) so low-probability exploratory reasoning tokens are not throttled, normalized strictly at the token level ($\sum_{i,t} m_{i,t}$). Paired in the rollout runner with **Dynamic Sampling** (discarding zero-variance all-correct / all-wrong prompt groups before packing) and **Overlong Reward Shaping** (soft linear length penalty before hard truncation).
  3. **`GSPO` (Qwen, 2025):** Shifts importance sampling to the **sequence level** via the length-normalized geometric likelihood ratio $s_i(\theta) = \exp\!\left(\frac{1}{|y_i|}\sum_{t \in y_i}(\ell_{i,t} - \ell^{\text{old}}_{i,t})\right)$ and clips $s_i(\theta)$ uniformly per sequence. Critical for stabilizing **MoE** RLVR runs where token-level ratios suffer severe variance under routing jitter.
  4. **`CISPO` (MiniMax, 2025):** Clips the importance weight inside a stop-gradient operator, $\mathcal{L}_{\text{CISPO}} = -\sum_t \hat{A}_t \cdot \mathrm{sg}(\mathrm{clip}(r_t, 1 - \epsilon_{\text{low}}, 1 + \epsilon_{\text{high}})) \log \pi_\theta(o_t \mid q, o_{<t})$, preserving constructive gradients on rare "fork" reasoning tokens instead of zeroing them out.
- **Entropy-collapse guards (`language/training`):** Tracks mean token policy entropy $H(\pi_\theta)$ per step in `MetricSink`, supports an optional entropy bonus (`"entropy_coef"`), and triggers a `WARN` or adaptive KL adjustment if policy entropy drops below a configured floor.
- **Rollout coordination & On-Policy Distillation (`applications/programs`):**
  - `sushiai align --method grpo|dapo|gspo|cispo`: Samples `G` completions per prompt via `Language::Generation::Generator`, applies `DAPO` dynamic sampling and overlong shaping, scores each completion via `RewardVerifier`, packs a `Data::Batch`, and runs `mu` inner updates through `GroupPolicyObjective`.
  - `sushiai align --method opd` (**On-Policy Distillation / GKD**, Agarwal et al., 2024): Samples live completions from the student policy, scores teacher logits on those exact student tokens, and trains via `Train::DistillationObjective` in Reverse-KL (`beta = 1.0`) or Generalized JSD (`beta = 0.5`) mode, transferring reasoning paths without offline exposure bias.

## Module placement and include rules

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `TransformerBlock` extensions (GQA, MLA, Gated Attention, QK-Norm, Value Residual, Sliding Window, Soft-Cap, YaRN, DyT/mHC/AttnRes), `MoEFeedForward` Aux-Loss-Free + Shared Experts + Z-Loss, `MultiTokenHead`, `NEFTune` hook (calling `NN::AdditiveUniformNoise`) | `language/blocks` | `config`, `failure`, `graph`, `nn`, `shape` (`dtype`, `seam` private) | `vision/*`, `layers/train`, `language/training`, `language/generation`, `language/text` |
| `BPE-Dropout` (`StreamEncoder::encode_dropout`) | `language/text` | `failure` | `core/data`, `layers/*`, `language/blocks`, `language/datasets` |
| `PackedTokenDataset`, `FIMTransform`, `MaskedLMCollator`, `SpanCorruptionCollator`, `InstructionDataset`, `PreferenceDataset`, `CorpusAudit` | `language/datasets` | `config`, `data`, `dtype`, `failure`, `shape`, `language/text` | `vision/*`, `layers/nn`, `layers/train`, `language/blocks`, `language/generation` |
| `NextTokenObjective` extensions, `ORPOObjective`, `SimPOObjective`, `DPOObjective`, `GroupPolicyObjective` (`GRPO`/`Dr. GRPO`/`DAPO`/`GSPO`/`CISPO`), `RewardVerifier` | `language/training` | `config`, `data`, `failure`, `graph`, `nn`, `train` (`allocation`, `dtype`, `seam`, `shape` private) | `language/generation` (must stay decoupled), `vision/*`, `layers/io`, `profile` in public headers |
| RLVR and OPD rollout loop (`sushiai align --method grpo|dapo|gspo|cispo|opd`) | `applications/programs` | `language/generation`, `language/training`, `language/datasets`, `layers/train`, `layers/io` | Internal headers (`Internal::`), `<sycl/sycl.hpp>` |

Note on calibration: `modules/language/training/include/SushiAI/language/training/temperature_scaling.hpp`
and `calibration_error.hpp` already implement `fit_temperature` and `expected_calibration_error`.
Under `ADAPTATION` phase 3, their implementation moves to `layers/train` so both vision and
language share it, while the two `language/training` headers remain as forwarding wrappers for API
stability.

## Literature and references

- Ainslie et al. (2023), *GQA*; Qiu et al. / Qwen (NeurIPS 2025), *Gated Attention for Large Language Models*; DeepSeek-AI (2024), *DeepSeek-V2 / V3* (MLA, Aux-Loss-Free MoE, Shared Experts, MTP); Dehghani et al. (2023), *QK-Norm*; Shazeer (2020), *SwiGLU*; Peng et al. (2023), *YaRN*.
- Bavarian et al. (2022), *Fill in the Middle*; Provilkov et al. (2020), *BPE-Dropout*; Jain et al. (2024), *NEFTune*.
- Rafailov et al. (2023), *DPO*; Hong et al. (2024), *ORPO*; Meng et al. (2024), *SimPO*; Wu et al. (arXiv:2508.05629, ICLR 2026), *On the Generalization of SFT* (DFT); Agarwal et al. (2024), *GKD* (On-Policy Distillation); Shao et al. (2024), *GRPO*; Liu et al. (2025), *Dr. GRPO*; Yu et al. / ByteDance (2025), *DAPO*; Zheng et al. / Qwen (2025), *GSPO*; MiniMax (2025), *CISPO*.
