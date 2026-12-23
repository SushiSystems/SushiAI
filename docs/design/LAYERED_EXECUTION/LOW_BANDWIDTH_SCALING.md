# Low-bandwidth distributed training

Companion to [README.md](README.md) (phases 10 and 11). Extends the five-machine master-star
distributed execution so training scales over 1 Gbps Ethernet and heterogeneous 6 to 12 GB devices
without worker-to-worker collectives.

Execution ruling (2026-12-19): the owner selected inline execution and delegated DiLoCo inner and
outer state placement and the compression protocols to the engineer. Both phases start only if the
measurements of phase 7 show the link bounds the step.

## Why 1 Gbps master-star needs algorithmic bandwidth reduction

As calculated in [README.md](README.md) ("What the link carries"), synchronous data-parallel
training over one 1 Gbps master link (117 MB/s payload) spends 1.2 s per direction on an 8.9 M
parameter model (YOLOv3-tiny) and 17 s per direction on a 124 M parameter model (GPT-2 small) at
every single optimizer step. Increasing micro-batch accumulation helps only until batch-size
efficiency degrades (critical batch size ceiling).

Two techniques solve this directly inside SushiAI's existing master-star `StepRecorder` and
`ReplicaKernel` seams with zero changes to SushiRuntime or SushiBLAS:

1. **DiLoCo (Distributed Low-Communication, Phase 10)**: Each worker runs $H$ local inner optimizer
   steps independently before returning a single pseudo-gradient $\Delta_k = \theta^{(t)} - \theta_k^{(t, H)}$,
   cutting network traffic by $H\times$ (e.g. $H = 16$ to $100$ reduces GPT-2 sync traffic from 17 s
   per step to 0.17 to 1.06 s amortized per step).
2. **Error-feedback gradient compression (phase 11)**: packs gradients at 16 or 8 bits with a
   per-worker error accumulator, so a synchronisation carries a half or a quarter of the bytes.

## Phase 10: DiLoCo local-SGD (`modules/core/distribution`)

### Algorithm and exact repeatability

DiLoCo (Douillard et al., 2023) splits optimization into two nested loops that map cleanly onto
SushiAI's master-star topology:

1. **Broadcast (master -> workers)**: Master publishes current outer parameters $\theta^{(t)}$ in
   the existing `TensorPack` parameter pack.
2. **Inner loop (each replica `k`, locally)**:
   - Unpacks $\theta^{(t)}$ into local model state and saves a snapshot copy $\theta_{\text{base}}$.
   - Executes $H$ local training steps (`inner_steps`, configurable in `cluster.diloco.inner_steps`)
     using its own inner optimizer (AdamW, Muon, or SGD) on $H$ consecutive deterministic local
     batches indexed by `(outer_step * H + h, replica_k)` via `ReplicaPlan`.
   - Computes the pseudo-gradient $\Delta_k = \theta_{\text{base}} - \theta_k^{(t, H)}$ and packs
     $\Delta_k$ (plus averaged loss and batch stats) into the existing result `TensorPack`.
3. **Outer sum (master)**: Master runs the existing `ordered_sum()` across replicas in fixed
   replica order weighted by $r_k / B$, producing $\bar{\Delta} = \sum_k \frac{r_k}{B} \Delta_k$.
4. **Outer update (master)**: Master applies outer Nesterov momentum (typical $\eta_{\text{outer}} = 0.7$,
   $\mu_{\text{outer}} = 0.9$):
   $$v^{(t+1)} = \mu_{\text{outer}} v^{(t)} + \bar{\Delta}, \qquad \theta^{(t+1)} = \theta^{(t)} - \eta_{\text{outer}} \left(\mu_{\text{outer}} v^{(t+1)} + \bar{\Delta}\right)$$
   and publishes $\theta^{(t+1)}$ into the parameter pack for outer step $t + 1$.

### Why this respects the existing `core/distribution` boundary

`modules/core/distribution/CMakeLists.txt` has `PUBLIC_DEPENDS config dtype execution failure graph shape`
and `PRIVATE_DEPENDS seam allocation hash`. It does **not** depend on `layers/nn`, `layers/train`,
or `core/optim`:

- **Inner steps stay behind `ReplicaModel`**: `ReplicaModel` (already in
  `modules/core/distribution/include/SushiAI/distribution/replica_model.hpp`) gains an optional
  `run_inner_steps(int32_t count, ...)` method implemented in `applications/programs` (`sushiai_worker`),
  where `layers/train` and `core/optim` are already linked. `core/distribution` never includes
  `layers/*`.
- **Outer Nesterov update stays self-contained**: The outer update operates on flat `TensorPack`
  segments (one `axpy`/`scal` sequence on SushiBLAS `Level1`, which `core/distribution` already
  links publicly via `SushiBLAS::sushiblas`), requiring no dependency on `core/optim`.
- **Deterministic replay and checkpoints**: Each replica's inner optimizer state persists across
  outer rounds on that worker (and checkpoints cleanly under `replica_<k>_inner.sushi` when
  resuming), while the master's outer Nesterov velocity `v` saves inside the master checkpoint's
  run-state section. On pinned worker assignments, two runs match bit-for-bit.
- **BatchNorm statistics under DiLoCo**: During synchronous data-parallel steps, `BufferUpdateRecorder`
  averages running BatchNorm stats on the master every step ([README.md](README.md)). During
  DiLoCo's $H$ local inner steps, each replica updates local BatchNorm stats and reports its end-of-round
  buffers for weighted averaging at the outer sync; for heterogeneous 6 to 12 GB GPUs running
  small micro-batches, models can alternatively swap `BatchNorm2d` for `NN::GroupNorm` +
  `WeightStandardization` ([ADAPTATION/MODERN_LAYERS_AND_INIT.md](../ADAPTATION/MODERN_LAYERS_AND_INIT.md)),
  eliminating cross-replica normalization drift completely.

### JSON configuration (`cluster.diloco`)

```json
"cluster": {
    "diloco": {
        "enabled": true,
        "inner_steps": 16,
        "outer_lr": 0.7,
        "outer_momentum": 0.9,
        "outer_nesterov": true
    }
}
```
*Source: not compiled*

## Phase 11: error-feedback gradient compression (`modules/core/distribution`)

Implemented as `CompressedGradientExchange`, a drop-in replacement for `GradientExchange` behind
the existing `Graph::StepRecorder` seam (`TrainingStep` and `Trainer` require zero changes).

### Compression seam

```cpp
namespace SushiAI::Distribution
{
    /** @brief Encodes and decodes flat gradient buffers with per-worker error feedback. */
    class GradientCompressor
    {
        public:
            virtual ~GradientCompressor() = default;
            [[nodiscard]] virtual Status compress(const SushiBLAS::Tensor& gradient,
                                                  SushiBLAS::Tensor& residual,
                                                  SushiBLAS::Tensor& wire_payload) noexcept = 0;
            [[nodiscard]] virtual Status decompress(const SushiBLAS::Tensor& wire_payload,
                                                    SushiBLAS::Tensor& out_gradient) noexcept = 0;
            [[nodiscard]] virtual std::size_t payload_bytes(std::size_t elements) const noexcept = 0;
    };
}
```
*Source: not compiled*

Every compressor applies **Error Feedback** (Karimireddy et al., 2019):

1. Add previous step's quantization/sparsification error: $g_{\text{eff}} = g + e_{t-1}$.
2. Compress: $c = \text{Encode}(g_{\text{eff}})$, $\hat{g} = \text{Decode}(c)$.
3. Save new residual locally on the worker: $e_t = g_{\text{eff}} - \hat{g}$.
4. Transmit compact `wire_payload` $c$ to master; master decodes each replica's payload in fixed
   replica order and feeds the decoded buffers into `ordered_sum()`.

### Supported compressors

`bf16` joins the two once [GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 6 adds the
type.

| Mode | Wire reduction (vs FP32) | Mechanics |
| --- | --- | --- |
| `fp16` / `bf16` | 2x | Casts float32 gradients to 16 bits with residual feedback, so updates below one unit in the last place are not lost; every tensor rank |
| `int8_block` | about 3.9x | Symmetric INT8 per block of 256 values with one `fp16` scale a block, with residual feedback; every tensor rank |

All modes compose cleanly with DiLoCo: compressing pseudo-gradients $\Delta_k$ every $H$ steps
multiplies the bandwidth savings of both methods.

## Module placement and include rules

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `DiLoCoConfig`, `OuterNesterovUpdater`, `GradientCompressor`, `FP16Compressor`, `Int8BlockCompressor`, `CompressedGradientExchange` | `core/distribution` | `config`, `dtype`, `execution`, `failure`, `graph`, `shape`, `SushiBLAS::sushiblas`, `SushiRuntime::placement`, `SushiRuntime::distributed` (`seam`, `allocation`, `hash` private) | `core/optim`, `layers/*` (`nn`, `train`, `io`), `vision/*`, `language/*`, `<sycl/sycl.hpp>` |
| `ReplicaModel::run_inner_steps` concrete implementation and CLI cluster wiring | `applications/programs` | `core/distribution`, `layers/train`, `layers/io`, `core/optim`, domain registration | Internal headers (`Internal::`), `<sycl/sycl.hpp>` |

## Literature and references

- Douillard et al. (2023), *DiLoCo: Distributed Low-Communication Training of Language Models*.
- Karimireddy et al. (2019), *Error Feedback Fixes SignSGD and other Gradient Compression Schemes*.
