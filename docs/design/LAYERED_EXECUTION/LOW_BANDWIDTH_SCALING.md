# Low-bandwidth distributed training and memory scaling

Companion to [README.md](README.md) (phases 10 to 14). Extends SushiAI's five-machine master-star
distributed execution so training scales efficiently over 1 Gbps Ethernet and heterogeneous 6 to
12 GB GPUs without requiring worker-to-worker collectives upfront.

Execution ruling (2026-12-19): the owner selected inline execution for phases 10 to 12 and
delegated DiLoCo inner/outer state placement, compression protocols, and ZeRO-1 gating to the
engineer.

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
2. **Error-Feedback Gradient Compression (phases 11, 13 and 14)**: Packs gradients into lower-bitwidth or
   low-rank representations with per-worker local error accumulation, cutting bytes per sync by
   2x to 16x while preserving full-precision convergence.

Phase 12 adds **ZeRO-1 optimizer state partitioning** and **backward-communication overlap** once
SushiRuntime adds worker-to-worker collectives (runtime phase 14).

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

### Streaming DiLoCo (`"streaming_shards": S`; Douillard et al., 2025)

Standard DiLoCo sends the entire parameter pack every $H$ steps, creating a sharp network burst on
the master's single 1 Gbps link while all workers wait idle. **Streaming DiLoCo** partitions the
model's parameter list into $S$ roughly equal byte shards (e.g. $S = 4$ or $8$) and staggers
synchronization across the inner loop: shard $s$ synchronizes its outer pseudo-gradient at inner
step $h \equiv s \pmod S$ (optionally compressed to 4-bit block deltas), overlapping wire transfer
of shard $s$ with local compute on inner step $h + 1$. Peak bandwidth drops by $S\times$ on top of
the $H\times$ frequency reduction while keeping replay order fixed and deterministic.

### JSON configuration (`cluster.diloco`)

```json
"cluster": {
    "diloco": {
        "enabled": true,
        "inner_steps": 16,
        "streaming_shards": 4,
        "outer_lr": 0.7,
        "outer_momentum": 0.9,
        "outer_nesterov": true
    }
}
```
*Source: not compiled*

## Phases 11, 13 and 14: error-feedback gradient compression (`modules/core/distribution`)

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

`fp16` and `int8_block` are phase 11, with the seam; `bf16` joins them when
[GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/README.md) phase 7 adds the type. `powersgd` and `topk`
are phase 13, `demo_dct` and `dion` phase 14.

| Mode | Wire reduction (vs FP32) | Mechanics and use case |
| --- | --- | --- |
| `fp16` / `bf16` | 2x | Casts float32 gradients to 16-bit with residual error feedback so sub-ULP updates are never lost. Zero convergence degradation; works on all tensor ranks. |
| `int8_block` | ~3.9x | Per-block (block size 256) symmetric INT8 quantization (`int8` values + one `fp16` scale per block) with residual feedback. Works on all tensor ranks. |
| `powersgd` | 8x to 32x | Rank-$r$ ($r \in \{1, 2, 4\}$) orthogonalized low-rank matrix factorization ($P = M Q, \hat{P} = \text{Ortho}(P), Q' = M^T \hat{P}$) warm-started from the previous step's $Q$ matrix (Vogels et al., 2019). Applied to 2D+ weight matrices (`M` reshaped to `[rows, cols]`); 1D biases/norms fall back to `fp16`. |
| `topk` | 10x to 100x | Keeps the top-$k$ magnitude entries (sparse `(uint32 index, fp16 value)` pairs) with local error feedback. Best paired with DiLoCo or large-batch synchronous steps where updates are sparse. |
| `demo_dct` (`DeMo`; Peng et al., 2024/2025) | 32x to 100x | Decoupled Momentum Optimization: applies a chunked 1D/2D orthonormal Discrete Cosine Transform ($\tilde{M}_t = P M_t P^\top$, chunk size 64) to each worker's local momentum buffer, transmits only the top-$k$ DCT frequency components, and subtracts transmitted components from the local momentum buffer as exact error feedback. Preserves low-frequency optimization signal far better than coordinate `topk` over 1 Gbps Ethernet. |
| `dion` (`Dion`; Ahn et al., 2025) | 8x to 32x | Distributed low-rank orthonormalization: combines Muon-style matrix orthogonalization with amortized rank-$r$ power iterations and error feedback on 2D+ matrices, achieving matrix-orthonormalized convergence at PowerSGD wire cost. |

All modes compose cleanly with DiLoCo: compressing pseudo-gradients $\Delta_k$ every $H$ steps
multiplies the bandwidth savings of both methods.

## Phase 12: ZeRO-1 optimizer sharding and comm overlap (collective-gated)

Phase 12 activates only after SushiRuntime ships worker-to-worker collectives (runtime phase 14,
adding `all_reduce`, `reduce_scatter`, and `all_gather` over ring or tree topologies) and
SushiAI's phase 8 measurements confirm the master link or optimizer VRAM is the bottleneck.

1. **ZeRO-1 optimizer state partitioning**:
   - Each of the $N$ replicas holds full model parameters $\theta$ and computes local gradients, but
     owns AdamW/Muon optimizer states ($m, v$, and FP32 master weights) for only its assigned slice
     $[P \cdot k / N, P \cdot (k + 1) / N)$ of parameters.
   - Backward runs `reduce_scatter` so replica `k` receives the summed gradients for its shard,
     executes its local `Optimizer` update on that shard alone, and broadcasts updated parameters
     via `all_gather`.
   - Memory impact: cuts per-replica optimizer state VRAM by $N\times$ (on 5 machines, AdamW FP32
     state drops from 12 bytes/param to 2.4 bytes/param per GPU).
2. **Bucketed backward-communication overlap**:
   - Groups gradients in reverse topological order into contiguous 25 MB buckets (`GradientBucket`).
   - As soon as all backward nodes writing a bucket complete, SushiRuntime's scheduler launches that
     bucket's `reduce_scatter` / `all_reduce` concurrently with earlier layers' backward compute,
     expressed strictly as graph task dependencies with no manual thread locks.

## Module placement and include rules

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| `DiLoCoConfig`, `StreamingShardSchedule`, `OuterNesterovUpdater`, `GradientCompressor`, `FP16Compressor`, `Int8BlockCompressor`, `PowerSGDCompressor`, `TopKCompressor`, `DeMoCompressor`, `DionCompressor`, `CompressedGradientExchange`, `ZeRO1Plan`, `GradientBucket` | `core/distribution` | `config`, `dtype`, `execution`, `failure`, `graph`, `shape`, `SushiBLAS::sushiblas`, `SushiRuntime::placement`, `SushiRuntime::distributed` (`seam`, `allocation`, `hash` private) | `core/optim`, `layers/*` (`nn`, `train`, `io`), `vision/*`, `language/*`, `<sycl/sycl.hpp>` |
| `ReplicaModel::run_inner_steps` concrete implementation and CLI cluster wiring | `applications/programs` | `core/distribution`, `layers/train`, `layers/io`, `core/optim`, domain registration | Internal headers (`Internal::`), `<sycl/sycl.hpp>` |

## Literature and references

- Douillard et al. (2023), *DiLoCo: Distributed Low-Communication Training of Language Models*; Douillard et al. (2025), *Streaming DiLoCo*.
- Peng et al. (2024/2025), *DeMo: Decoupled Momentum Optimization*; Ahn et al. (2025), *Dion: Distributed Orthonormalized Updates*.
- Karimireddy et al. (2019), *Error Feedback Fixes SignSGD and other Gradient Compression Schemes*.
- Vogels et al. (2019), *PowerSGD: Practical Low-Rank Gradient Compression for Distributed Optimization*.
- Rajbhandari et al. (2020), *ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*.
