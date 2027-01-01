# Training graph scaling, checkpointing, attention, and precision

Companion to [README.md](README.md) (phases 4 to 14). Covers general activation checkpointing,
graph operations for attention and quantisation, expanded kernel fusion, mixed-precision gradient
verification, and the additions that wait on a SushiBLAS release.

Execution ruling (2026-12-19): the owner selected inline execution and delegated IR op contracts,
checkpoint pass design and SushiBLAS seam boundaries to the engineer. Phases 4, 5 and 7 to 11 are
SushiAI's own work on the pinned SushiBLAS tag; phases 6 and 12 to 14 advance only when a tagged
SushiBLAS MINOR release lands (`api-stability` rule 4).

## Phase 4: General segment activation checkpointing (`modules/core/graph`)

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

## Phases 5 and 7 to 11: new IR operations, fused kernels and the mixed-precision gradient check

### `K_SDPA` and `K_SDPA_BACKWARD` (`modules/core/ops`, `core/graph`, `core/autograd`)

Scaled Dot-Product Attention (`softmax(Q K^T * scale + mask) V`) is currently lowered as six
separate IR nodes that materialize the full `[N, H, T, T]` score and probability matrices in VRAM.
At $T = 2048, H = 12, N = 4$, one attention matrix alone is 768 MB in float32.

- **Op definition (`modules/core/ops`)**: `K_SDPA` takes `Q [N, H_q, T_q, D]`, `K [N, H_kv, T_k, D]`,
  `V [N, H_kv, T_k, D]`, optional additive/boolean `mask`, and attributes `scale`, `is_causal` and
  `window_size`. Outputs are `O [N, H_q, T_q, D]`, log-sum-exp vector `L [N, H_q, T_q]`
  (needed for FlashAttention backward without storing `P`).
- **Two-lane lowering (`modules/core/graph`)**:
  - *Lane A (immediate, the pinned SushiBLAS)*: Composed lowering emitting GQA repeat + batched GEMM +
    causal and window mask + row softmax + GEMM, identical to today's numerics and passing full
    `autograd` checks on `K_SDPA_BACKWARD`.
  - *Lane B (phase 12, tagged SushiBLAS release)*: Single fused tiled FlashAttention-2 call keeping
    `S` and `P` in on-chip SRAM with $O(T)$ HBM footprint.
- Separating the IR op (phase 5) from the tiled SYCL kernel (phase 12) lets `CausalSelfAttention`,
  `PSA` vision attention, and `autograd` adopt `K_SDPA` immediately and inherit FlashAttention-2
  automatically when the SushiBLAS pin updates.

### `K_FAKE_QUANTIZE` (`modules/core/ops`, `core/graph`, `core/autograd`, `core/device_kernels`)

Supports quantisation-aware training with learned step sizes (`ADAPTATION` phase 12):

- **Forward**: Takes `x` and a learnable or fixed `scale`; a `FakeQuantGrid` in the attributes
  holds `q_min`, `q_max`, the integer zero point, the axis that shares a scale (whole tensor, first
  axis or last) and the factor on the scale's gradient. Computes
  `y = (clamp(round(x / scale) + zero_point, q_min, q_max) - zero_point) * scale`. The zero point is
  an attribute, not an input: a trained zero point has no gradient worth taking and calibration
  fixes it before the graph is built.
- **Backward (`core/autograd`)**:
  - $\partial L / \partial x$ uses the Straight-Through Estimator (STE): passes `dy` through where
    `q_min <= round(x / scale) + zero_point <= q_max` and zeros outside the clamp range.
  - $\partial L / \partial \text{scale}$ is the LSQ gradient (Esser et al., 2020) times the grid's
    factor, which the layer sets to $1 / \sqrt{N \cdot q_{\max}}$ so learned step sizes train stably
    alongside network weights.
- **Kernel**: One `record_fake_quantize` kernel in `modules/core/device_kernels` writes the value,
  the clamp mask or the step term over `SushiBLAS::Dispatch::execute_broadcast`; the lowering calls
  it for the three operations. The reductions of the scale gradient are the graph's `sum_along`.

### Fusion catalog expansion (`modules/core/graph`, `modules/core/device_kernels`)

Every fused kernel below can be built immediately in `modules/core/device_kernels` (`sushiai_device`)
on the pinned SushiBLAS tag using `SushiBLAS::Dispatch` (matching `adamw_kernels.cpp` and
`fused_kernels.cpp`), without waiting for a sibling release. Every new fusion keeps the unfused
path intact as a reference oracle and is gated by `FusionSelector` measurements (`performance`
skill: never claim a speedup without a timed run):

| Fusion | Where | Motivation and design |
| --- | --- | --- |
| `K_GEMM_BIAS_SILU` | `core/ops` + `core/device_kernels` + `core/graph` | Mirrors `record_gemm_bias_gelu` (`graph_kernels.hpp:95`) with a pre-activation spill tensor `aux` for exact SiLU backward. Accelerates YOLO C2f/C3k2 heads and SwiGLU projections. |
| `K_FUSED_LOG_SOFTMAX_NLL` (B-106) and Chunked Cross-Entropy (B-107) | `core/ops` + `core/device_kernels` + `core/graph` | Eliminates the `[N * T, V]` logit/log-prob materialization for language and high-class-count segmentation. Chunked mode projects hidden states `[N * T, D]` in row chunks of `C_rows` (e.g. `1024`), computing exact forward loss and accumulating `dH` and `dW_lm_head` chunk by chunk. For `N * T = 8192, V = 50257`, peak logit memory drops from 1.65 GB (float32) to 205 MB (at `C_rows = 1024`) with exact gradients. |
| `K_FUSED_SWIGLU` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass forward `silu(gate) * up` and fused backward computing `(d_gate, d_up)` in one memory pass (matching Liger Kernel / Unsloth), cutting SwiGLU activation traffic in ViTs and transformers. |
| `K_FUSED_RMS_NORM` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass mean-square + normalize + scale forward kernel and single-pass backward kernel, replacing 6 unfused nodes per `RMSNorm` call. |
| `K_FUSED_ROPE` | `core/ops` + `core/device_kernels` + `core/graph` | Single-pass rotary pair rotation forward and inverse-angle backward, replacing split/slice/mul/add/concat chains in `NN::RotaryTurn`. |
| `K_BATCHNORM2D` and its gradient (B-218) | `core/device_kernels` + `core/graph` | A batch norm records two tasks a pass. Forward: one fold gives a channel its mean, variance and inverse deviation, then one kernel normalises. Backward: one fold gives the gradients of the scale and the shift, then one kernel writes the input's. A fold keeps each sum as a pair of floats, because one pass over raw squares loses the variance of a channel whose mean is far above its deviation. `fuse_batch_norms` puts the SiLU or the leaky ReLU behind the norm into the same kernels; the gradient computes the normalised image again and the step keeps no copy of it. |
| `K_FREE_BOX_LOSS`, `K_LOGISTIC_LOSS` and their gradients | `core/ops` + `core/device_kernels` + `core/graph` + `core/autograd` | The box, distribution and class terms of an anchor-free detection level in one fold each and their gradients in one kernel each, where the primitive form records about 300 a level. They are operations a trace emits, since a pass would have to match that whole subgraph. The primitive form stays the oracle of their tests, in `tests/support/detection_loss_graphs.hpp`. |

### Convolutions that read the image (phase 14)

A convolution was traced as IM2COL, a product, a bias and a reshape, and both of its gradients as
products over the matrix IM2COL wrote. For YOLOv8n at batch 16 and 640 pixels those matrices were most
of the arena, and writing them, reading them back and scattering the input gradient took about as long
as the products.

- **The trace keeps its form.** `fuse_convolutions` runs over the finished graph, before the casts, and
  replaces each product over gathered windows by a node that reads the image. The gradient rules, the
  gradient checks and the host evaluator see the primitive form, which stays the oracle of the pass.
- **The kernels are SushiBLAS's.** `SpatialOps::convolution` and its two gradients draw their tiles from
  the image through an operand policy of the same tiled product a GEMM runs, so a convolution takes
  every improvement of that product. The bias and the SiLU or the leaky ReLU run on the finished tile.
- **The pass declines quietly.** A product whose result has a second reader, or is read from outside the
  graph, keeps its form, and so does any type but HALF and FLOAT32.
- **A sum of padded slices is a concatenation.** The gradient of a channel split adds zero-padded
  copies of the slices. `fuse` writes one CONCAT_CHANNELS when the slices fill the channels once each.

### Mish as one node (phase 15)

Mish was traced as SOFTPLUS, TANH and MUL, five device tasks a layer with its gradient, and the chain kept
the convolution and the batch normalisation before it from fusing. YOLOv4 has 72 such layers; they took 8 of
the 24 ms of an inference pass on the RTX 3080 Ti. `K_MISH` and `K_MISH_BACKWARD` are one kernel each in
SushiBLAS, and Mish joins SiLU and the leaky ReLU in the fused convolution and the fused batch normalisation.

### A forward pass in half (phase 16)

- **The type follows the work.** `InferencePrecisionPolicy` narrows the products, the activations and the
  operations that move or add elements, so a whole backbone runs without a cast. What needs range or digits keeps
  FLOAT32: exponentials, roots, quotients, row sums, normalisations and GELU.
- **The weights are converted once.** `narrow_parameters` turns a weight that only casts to HALF read into a HALF
  leaf, and the step computes from a converted copy of the state. The file and the caller's state keep FLOAT32.
- **A convolution narrows only onto the matrix units.** They load 8 HALF elements of a channel run at a time.
  Where the channels do not divide by 8, HALF runs on the SIMT lanes and is slower than FLOAT32: the first layer of
  YOLOv8n took 5.9 ms against 1.2 on 16 images. `PrecisionQuery::channel_factor` carries the channels to the
  policy, and the mixed-precision training policy asks the same question.
- **The outputs leave in one copy.** `HostReadback` records the copies of all outputs into pinned memory. The
  77 MB of 16 images took 17.7 ms through pageable memory and take about 3.

### Mixed-precision `gradcheck` (B-205)

`modules/core/autograd/source/gradcheck.cpp` currently checks float32 and float64 graphs only.
Phase 11 adds `gradcheck_mixed_precision(graph, policy)` which compiles the graph under
`MixedPrecisionPolicy` (Half activations, Float32 master reductions/norms), runs finite-difference
perturbations in Float64 reference mode, and verifies analytical backward gradients stay within
calibrated Half tolerances without silent `NaN`/`Inf` underflow.

## Phases 6, 12 and 13: additions that wait on a SushiBLAS release

Per `api-stability` rule 4, SushiAI never depends on a SushiBLAS branch. Each item below is raised
against SushiBLAS as a clean additive MINOR release, pinned in `cli/sushistack.deps.toml` in a
single `build(deps)` commit once tagged and tested:

| SushiBLAS addition | Unblocks in SushiAI | SushiAI integration seam |
| --- | --- | --- |
| `DataType::BFloat16` (B-109) across BLAS, elementwise, reductions, casts (phase 6) | Eliminates loss scaling (`LossScaler`) on modern GPUs; same dynamic range as FP32 (`1e-38` to `3e38`). | `core/dtype` adds `DType::BFloat16`; `MixedPrecisionPolicy` adds `bfloat16` preset; `LossScaler` becomes pass-through. An update without a float32 master rounds stochastically, keyed by `(seed, run_count, element_index)` through SplitMix64, so it stays bit-reproducible. |
| Tiled FlashAttention-2 forward and backward kernel (phase 12) | Sub-linear attention memory ($O(T)$) for long-context LLMs and high-res ViTs. | Drops directly into `K_SDPA` / `K_SDPA_BACKWARD` Lane B lowering. |
| Packed INT8 dequantising GEMM (phase 13) | Real INT8 speed and memory for quantised models. | Consumed by the quantised linear and convolution layers (`ADAPTATION` phases 12 and 13). |

## Module placement and include rules

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `K_SDPA`, `K_SDPA_BACKWARD`, `K_FAKE_QUANTIZE`, `K_GEMM_BIAS_SILU`, `K_FUSED_SWIGLU`, `K_FUSED_LOG_SOFTMAX_NLL`, `K_FUSED_RMS_NORM`, `K_FUSED_ROPE` | `core/ops` | `SushiRuntime::core` only | Every other SushiAI module, SushiBLAS |
| `CheckpointSegment`, `checkpoint_segments`, new lowerings, `FusionSelector` rules | `core/graph` | `allocation`, `dtype`, `execution`, `failure`, `ops`, `seam`, `shape` (`device_kernels`, `profile` private) | `core/autograd`, `core/optim`, `layers/*`, `vision/*`, `language/*`, `profile` in public headers |
| `K_SDPA`, `K_FAKE_QUANTIZE`, `K_FUSED_*` backward rules, mixed-precision `gradcheck` | `core/autograd` | `failure`, `graph`, `ops` (`dtype` private) | `core/optim`, `core/device_kernels`, `layers/*`, domains |
| New SYCL kernels (`record_gemm_bias_silu`, `record_fake_quantize_*`, `record_fused_rmsnorm_*`, `record_fused_rope_*`, `record_fused_log_softmax_nll`) | `core/device_kernels` | `SushiBLAS::sushiblas`, `SushiRuntime::core`, `SushiRuntime::api`, `device_kernels/export.hpp` | Every other SushiAI module (`device_kernels` is `STANDALONE`); `<sycl/sycl.hpp>` stays in `.cpp` only |
| `Trace::begin_checkpoint_segment` / `end_checkpoint_segment` | `layers/nn` | `config`, `dtype`, `failure`, `graph`, `seam`, `shape` | `core/autograd`, `core/optim`, `layers/train`, domains |

## Literature and references

- Chen et al. (2016), *Training Deep Nets with Sublinear Memory Cost* (Gradient Checkpointing).
- Dao (2023), *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*.
- Esser et al. (2020), *Learned Step Size Quantization (LSQ)*.
- Wijmans et al. (2024), *Cut Your Losses in Large-Vocabulary Language Models* (Chunked Cross-Entropy).
- Micikevicius et al. (2022), *FP8 Formats for Deep Learning*; Castro et al. (NeurIPS 2025), *Quartet*. Both set aside: the table in [README.md](README.md).
