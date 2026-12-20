# Training graph scaling, checkpointing, attention, and precision

Companion to [README.md](README.md) (phases 5 to 16). Covers general activation checkpointing,
graph operations for modern attention and quantization, expanded kernel fusion, mixed-precision
gradient verification, and the sibling-gated SushiBLAS precision roadmap.

Execution ruling (2026-12-19): the owner selected inline execution for these phases and delegated
IR op contracts, checkpoint pass design, and SushiBLAS seam boundaries to the engineer. Phases 5, 6
and 8 to 13 are SushiAI's own work and run on the pinned SushiBLAS v0.4.2; phases 7 and 14 to 16
advance only when a tagged SushiBLAS MINOR release lands (`api-stability` rule 4). The split into
one unit of work per phase is ruling 11 of [README.md](README.md), of 2026-12-20.

## Phase 5: General segment activation checkpointing (`modules/core/graph`)

`modules/core/graph/source/rematerialise.cpp` already implements `rematerialise_im2col(Graph&)`,
which clones `K_IM2COL` nodes before their backward consumers and demotes the forward column
matrix to `Lifetime::Scratch`. That saves memory for convolutions alone. Deep transformers and
vision backbones need general block-level activation checkpointing so a 6 to 12 GB GPU can train
larger contexts and batch sizes.

### Graph IR representation and pass

Instead of adding control-flow nodes to the IR, checkpointing uses a pure host-lane IR transform
pass (`modules/core/graph/source/rematerialise_segments.cpp`) operating on explicit segment
boundaries recorded during tracing:

```cpp
namespace SushiAI::Graph
{
    /** @brief Identifies a contiguous range of forward nodes marked for rematerialisation. */
    struct CheckpointSegment
    {
        NodeID begin_node = 0;          ///< First forward node in the segment (inclusive).
        NodeID end_node = 0;            ///< One past the last forward node (exclusive).
        std::vector<ValueID> inputs;    ///< Values entering the segment that stay live.
        std::vector<ValueID> outputs;   ///< Segment outputs kept across forward.
    };

    /** @brief Clones forward segment nodes immediately before their backward consumers and
     *         demotes interior segment activations to Lifetime::Scratch. */
    [[nodiscard]] Status checkpoint_segments(Graph& graph,
                                             SushiRuntime::span<const CheckpointSegment> segments) noexcept;
}
```
*Source: not compiled*

### How the pass works

1. **Tracing (`modules/layers/nn`)**: `NN::Trace::begin_checkpoint_segment()` and
   `end_checkpoint_segment()` record `CheckpointSegment` ranges on the trace metadata when a block
   has `"checkpoint": true` in `model.json` (or when a global policy marks every `k`-th block).
   Because `nn` already depends publicly on `graph`, this requires no new module edge.
2. **Differentiation (`modules/core/autograd`)**: Reverse-mode differentiation runs unchanged on the
   uncheckpointed forward graph, attaching backward nodes that consume interior forward values.
3. **Rematerialisation pass (`modules/core/graph`)**: Runs after `autograd::differentiate()` and
   before `MemoryPlan`:
   - Identifies every interior value `v` produced inside `[begin_node, end_node)` that is consumed
     by at least one backward node outside the segment and is not in `segment.outputs`.
   - Clones the minimal subgraph of `[begin_node, end_node)` needed to recompute those interior
     values right before the earliest backward consumer of the segment, reusing `segment.inputs`.
   - Rewires all backward consumers of the segment to read the cloned values.
   - Demotes the original forward interior values from `Lifetime::Saved` to `Lifetime::Scratch` so
     `MemoryPlan` immediately reuses their arena slots across subsequent blocks.
4. **Deterministic RNG preservation**: Any `K_DROPOUT` node cloned during rematerialisation copies
   the exact `site_seed` attribute of its forward counterpart. Because `CompiledStep::run` keys the
   Bernoulli draw by `(site_seed, run_index, element)`, the recomputed dropout mask inside backward
   equals the forward mask bit-for-bit without saving the mask buffer across the whole forward pass.
5. **No-op safety for non-pure nodes**: Nodes with side effects or buffer updates (such as
   `K_BATCH_NORM2D` running-stat updates) are flagged so the cloned backward recomputation skips
   the `BufferUpdateRecorder` stat write, preventing double updates to running mean and variance.

### Memory impact

For an $L$-block transformer, peak saved activation memory drops from $O(L \cdot B \cdot T \cdot D)$
to $O(\sqrt{L} \cdot B \cdot T \cdot D)$ (or $O(L \cdot B \cdot T \cdot D_{\text{boundary}} + \text{one block})$
when checkpointing every block), cutting `MemoryPlan::arena_bytes()` by at least 50% on a 12-block
model at the cost of one extra forward pass per checkpointed block.

## Phases 6 and 8 to 13: new IR operations, fused kernels and the mixed-precision gradient check

### `K_SDPA` and `K_SDPA_BACKWARD` (`modules/core/ops`, `core/graph`, `core/autograd`)

Scaled Dot-Product Attention (`softmax(Q K^T * scale + mask) V`) is currently lowered as six
separate IR nodes that materialize the full `[N, H, T, T]` score and probability matrices in VRAM.
At $T = 2048, H = 12, N = 4$, one attention matrix alone is 768 MB in float32.

- **Op definition (`modules/core/ops`)**: `K_SDPA` takes `Q [N, H_q, T_q, D]`, `K [N, H_kv, T_k, D]`,
  `V [N, H_kv, T_k, D]`, optional additive/boolean `mask`, and attributes `scale`, `is_causal`,
  `window_size`, `logit_cap`. Outputs are `O [N, H_q, T_q, D]`, log-sum-exp vector `L [N, H_q, T_q]`
  (needed for FlashAttention backward without storing `P`), and an optional `[H_q]` per-head maximum
  pre-softmax logit vector `S_max` (consumed by `QK-Clip` in `TRAINING_ENGINE` phase 5 without
  materializing `[N, H, T, T]`).
- **Two-lane lowering (`modules/core/graph`)**:
  - *Lane A (immediate, SushiBLAS v0.4.2)*: Composed lowering emitting GQA repeat + batched GEMM +
    causal/window/soft-cap mask + row softmax + GEMM, identical to today's numerics and passing full
    `autograd` checks on `K_SDPA_BACKWARD`.
  - *Lane B (phase 14, tagged SushiBLAS release)*: Single fused tiled FlashAttention-2 call keeping
    `S` and `P` in on-chip SRAM with $O(T)$ HBM footprint.
- Separating the IR op (phase 6) from the tiled SYCL kernel (phase 14) lets `CausalSelfAttention`,
  `PSA` vision attention, and `autograd` adopt `K_SDPA` immediately and inherit FlashAttention-2
  automatically when the SushiBLAS pin updates.

### `K_FAKE_QUANTIZE` (`modules/core/ops`, `core/graph`, `core/autograd`, `core/device_kernels`)

Supports QAT, LSQ, and BitNet 1.58-bit training (`ADAPTATION` phases 14 and 16):

- **Forward**: Takes input `x`, learnable or fixed `scale`, optional `zero_point`, and attributes
  `q_min`, `q_max`, `per_channel_axis`, `mode` (`affine` or `ternary_absmean`). Computes
  `y = (clamp(round(x / scale) + zero_point, q_min, q_max) - zero_point) * scale`.
- **Backward (`core/autograd`)**:
  - $\partial L / \partial x$ uses the Straight-Through Estimator (STE): passes `dy` through where
    `q_min <= round(x / scale) + zero_point <= q_max` and zeros outside the clamp range.
  - $\partial L / \partial \text{scale}$ uses the exact LSQ analytical gradient (Esser et al., 2020),
    including the $1 / \sqrt{N \cdot q_{\max}}$ gradient scale normalization so learned step sizes
    train stably alongside network weights.
- **Kernel**: Forward and backward kernels live in `modules/core/device_kernels` (exported via
  `graph_kernels.hpp`) and are called privately by `core/graph/source/lowering/`.

### `K_RANDOM_UNIFORM` (`modules/core/ops`, `core/graph`, `core/autograd`)

Backs `NN::AdditiveUniformNoise` (NEFTune) and future continuous-noise regularization without
misusing Bernoulli `K_DROPOUT`:

- **Forward**: Draws deterministic uniform values in `[low, high)` using the exact host-prelude
  SplitMix64 `(site_seed, run_index, element)` seam already established by `dropout_mask.cpp`,
  upgrading automatically when SushiBLAS adds `PositionedRandomOps::uniform`.
- **Backward**: Leaf noise carries `requires_grad = false` (zero gradient rule needed; additive
  `K_ADD` passes `dy` straight through to the embeddings).

### `K_HADAMARD` (`modules/core/ops`, `core/graph`, `core/autograd`, `core/device_kernels`)

Backs `QuaRot` / `SpinQuant` outlier-free 4-bit quantization (`ADAPTATION` phase 15) and future
micro-scaled FP4 training (`Quartet`):

- **Forward**: Normalized Fast Walsh-Hadamard Transform ($y = \frac{1}{\sqrt{D}} H_D x$) along the
  last axis (power-of-two $D$, or block-padded to power-of-two blocks of size `B` such as `64` or
  `128`) computed in $O(D \log D)$ inside one `core/device_kernels` butterfly kernel on SushiBLAS
  v0.4.2.
- **Backward (`core/autograd`)**: Because the normalized Hadamard matrix is symmetric and
  orthogonal ($H^\top = H = H^{-1}$), the backward rule of `K_HADAMARD` is `K_HADAMARD` itself
  (zero extra kernel).

### Fusion catalog expansion (`modules/core/graph`, `modules/core/device_kernels`)

Every fused kernel below can be built immediately in `modules/core/device_kernels` (`sushiai_device`)
on the pinned SushiBLAS v0.4.2 tag using `SushiBLAS::Dispatch` (matching `adamw_kernels.cpp` and
`fused_kernels.cpp`), without waiting for a sibling release. Every new fusion keeps the unfused
path intact as a reference oracle and is gated by `FusionSelector` measurements (`performance`
skill: never claim a speedup without a timed run):

| Fusion | Where | Motivation and design |
| --- | --- | --- |
| `K_GEMM_BIAS_SILU` | `core/ops` + `core/device_kernels` + `core/graph` | Mirrors `record_gemm_bias_gelu` (`graph_kernels.hpp:95`) with a pre-activation spill tensor `aux` for exact SiLU backward. Accelerates YOLO C2f/C3k2 heads and SwiGLU projections. |
| `K_FUSED_LOG_SOFTMAX_NLL` (B-106) and Chunked Cross-Entropy (B-107) | `core/ops` + `core/device_kernels` + `core/graph` | Eliminates the `[N * T, V]` logit/log-prob materialization for language and high-class-count segmentation. Chunked mode projects hidden states `[N * T, D]` in row chunks of `C_rows` (e.g. `1024`), computing exact forward loss and accumulating `dH` and `dW_lm_head` chunk by chunk. For `N * T = 8192, V = 50257`, peak logit memory drops from 1.65 GB (float32) to 205 MB (at `C_rows = 1024`) with exact gradients. |
| `K_FUSED_SWIGLU` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass forward `silu(gate) * up` and fused backward computing `(d_gate, d_up)` in one memory pass (matching Liger Kernel / Unsloth), cutting SwiGLU activation traffic in both LLMs and ViTs. |
| `K_FUSED_RMS_NORM` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass mean-square + normalize + scale forward kernel and single-pass backward kernel, replacing 6 unfused nodes per `RMSNorm` call. |
| `K_FUSED_ROPE` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass rotary pair rotation forward and inverse-angle backward, replacing split/slice/mul/add/concat chains in `NN::RotaryTurn`. |
| `K_FUSED_BATCH_NORM2D` (B-218) | `core/device_kernels` + `core/graph` | Merges the three existing BN forward tasks (`mean`, `sq_dev`, `apply`) into one Welford reduction + apply kernel where channel count fits local memory. |

### Mixed-precision `gradcheck` (B-205)

`modules/core/autograd/source/gradcheck.cpp` currently checks float32 and float64 graphs only.
Phase 13 adds `gradcheck_mixed_precision(graph, policy)` which compiles the graph under
`MixedPrecisionPolicy` (Half activations, Float32 master reductions/norms), runs finite-difference
perturbations in Float64 reference mode, and verifies analytical backward gradients stay within
calibrated Half tolerances without silent `NaN`/`Inf` underflow.

## Phases 7 and 14 to 16: additions that wait on a SushiBLAS release

Per `api-stability` rule 4, SushiAI never depends on a SushiBLAS branch. Each item below is raised
against SushiBLAS as a clean additive MINOR release, pinned in `cli/sushistack.deps.toml` in a
single `build(deps)` commit once tagged and tested:

| SushiBLAS addition | Unblocks in SushiAI | SushiAI integration seam |
| --- | --- | --- |
| `DataType::BFloat16` (B-109) across BLAS, elementwise, reductions, casts (phase 7) | Eliminates loss scaling (`LossScaler`) on modern GPUs; same dynamic range as FP32 (`1e-38` to `3e38`). | `core/dtype` adds `DType::BFloat16`; `MixedPrecisionPolicy` adds `bfloat16` preset; `LossScaler` becomes pass-through. An update without a float32 master rounds stochastically, keyed by `(seed, run_count, element_index)` through SplitMix64, so it stays bit-reproducible. |
| Tiled FlashAttention-2 forward/backward kernel | Sub-linear attention memory ($O(T)$) for long-context LLMs and high-res ViTs. | Drops directly into `K_SDPA` / `K_SDPA_BACKWARD` Lane B lowering. |
| Packed INT8 / INT4 / 2-bit ternary dequant-GEMM | True VRAM savings for QLoRA frozen bases (`NF4`) and BitNet 1.58-bit inference/training. | Consumed by `NN::QuantizedLinear` (`ADAPTATION` phases 9 and 16). |
| Sparse Grouped-GEMM + row compaction (`B10`) | Compute-saving sparse MoE where each expert runs only on its routed tokens. | Replaces dense stacked dispatch inside `Language::Blocks::MoEFeedForward`. |

## Module placement and include rules

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `K_SDPA`, `K_SDPA_BACKWARD`, `K_FAKE_QUANTIZE`, `K_RANDOM_UNIFORM`, `K_HADAMARD`, `K_GEMM_BIAS_SILU`, `K_FUSED_SWIGLU`, `K_FUSED_LOG_SOFTMAX_NLL`, `K_FUSED_RMS_NORM`, `K_FUSED_ROPE` | `core/ops` | `SushiRuntime::core` only | Every other SushiAI module, SushiBLAS |
| `CheckpointSegment`, `checkpoint_segments`, new lowerings, `FusionSelector` rules | `core/graph` | `allocation`, `dtype`, `execution`, `failure`, `ops`, `seam`, `shape` (`device_kernels`, `profile` private) | `core/autograd`, `core/optim`, `layers/*`, `vision/*`, `language/*`, `profile` in public headers |
| `K_SDPA`, `K_FAKE_QUANTIZE`, `K_FUSED_*` backward rules, mixed-precision `gradcheck` | `core/autograd` | `failure`, `graph`, `ops` (`dtype` private) | `core/optim`, `core/device_kernels`, `layers/*`, domains |
| New SYCL kernels (`record_gemm_bias_silu`, `record_fake_quantize_*`, `record_fused_rmsnorm_*`, `record_fused_rope_*`, `record_fused_log_softmax_nll`) | `core/device_kernels` | `SushiBLAS::sushiblas`, `SushiRuntime::core`, `SushiRuntime::api`, `device_kernels/export.hpp` | Every other SushiAI module (`device_kernels` is `STANDALONE`); `<sycl/sycl.hpp>` stays in `.cpp` only |
| `Trace::begin_checkpoint_segment` / `end_checkpoint_segment` | `layers/nn` | `config`, `dtype`, `failure`, `graph`, `seam`, `shape` | `core/autograd`, `core/optim`, `layers/train`, domains |

## Literature and references

- Chen et al. (2016), *Training Deep Nets with Sublinear Memory Cost* (Gradient Checkpointing).
- Dao (2023), *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*.
- Esser et al. (2020), *Learned Step Size Quantization (LSQ)*.
- Wijmans et al. (2024), *Cut Your Losses in Large-Vocabulary Language Models* (Chunked Cross-Entropy).
- Micikevicius et al. (2022), *FP8 Formats for Deep Learning*; Castro et al. (NeurIPS 2025), *Quartet: Native FP4 Training Can Be Optimal for Large Language Models*. Both read and set aside: ruling 12 of [README.md](README.md).
