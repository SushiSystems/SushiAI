# Graph capabilities

**Status:** Open — phases 3-6, 8, 10-16 to be verified

**About:** The changes below SushiAI's layers tier that lift the limits found while the language, dataset, model-import and Darknet work was written in October 2026.
**Modules:** modules/core/autograd, modules/core/graph, modules/core/ops, modules/core/device_kernels

## Problem

The changes below SushiAI's layers tier that lift the limits found while the language, dataset,
model-import and Darknet work was written in October 2026. The session that owns SushiRuntime
and SushiBLAS carries out the three pages for them; the SushiAI session carries out the graph page.

How to read a path: one that starts with `sushiblas/` or `sushiruntime/` is in that sibling
checkout, and every other path is in this repository. A path under a heading "Adds" comes with the
phase of its item. Line numbers are those of the checkouts when the plan was written; their commits
are in the graph capabilities sources report in the version history.

The item pages state each limit as the code had it before its phase; the Phases table says which
items are built. A cost stated there was read from the code or estimated before the work, and each
estimate names the benchmark that replaces it.

## Solution

No item changes or removes an existing public declaration of SushiBLAS or SushiRuntime, so no
consumer, SushiEngine included, has to change to keep compiling. The author of this plan did
not read SushiEngine; that statement rests on the plan adding declarations only.

Ruled on 2026-10-11. The owner approved the new operation modules and delegated the rest to
the engineer of the SushiAI session, who took the recommendation in each case:

| # | Subject | Ruling | By |
| --- | --- | --- | --- |
| 1 | Two operation modules in SushiBLAS, `indexing` and `broadcast`, and one kernel module, `index_kernels` | As written. Not members on `SparseOps` and `ElementwiseOps`, whose contracts say the opposite of what the new operations do | Owner |
| 2 | An index out of range | Defined in every build type: zero on a gather, skipped on a transpose. SushiAI adds its own named error above it (A5) | Engineer |
| 3 | `BroadcastOps` and `ColumnMajor` | Refused in the first release. If SushiEngine needs it, the geometry rule gets a second arm | Engineer |
| 4 | Bilinear sampling | Half-pixel centres, integer scales. An `align_corners` form would be a further pair of operations, added when a model needs it | Engineer |
| 5 | The positioned random fill | `PositionedRandomOps` as its own view with one fill (Bernoulli); more distributions on evidence | Engineer |
| 6 | R1 and layer 2 of `GRAPH_REPLAY.md` | The sentence stands as SushiRuntime's contract in `sushiruntime/modules/engine/graph/README.md`, and `Medium_ReplayHostWrite` replays a plan around a host write on every device | Engineer |
| 7 | B6, the error-function GELU | Not now. It waits for a model trained with that form to be imported | Engineer |
| 8 | Releases | SushiBLAS tags a MINOR release at the end of phase 2 and of phase 3; SushiAI moves its pin in one `build(deps)` commit each time | Engineer |
| 9 | B7 and B8 | Inside the last build of the v0.4.0 migration: two test files and two paragraphs | Engineer |
| 10 | Phases 4 to 13 (2026-12-19) | Inline execution for activation checkpointing, `K_SDPA`, `K_FAKE_QUANTIZE`, expanded fusion and the mixed-precision gradient check, on the pinned SushiBLAS tag. Phases 6, 12 and 13 advance only on tagged SushiBLAS MINOR releases ([TRAINING_GRAPH_SCALING.md](TRAINING_GRAPH_SCALING.md)) | Owner / Engineer |
| 11 | Modules | This topic owns `modules/core/ops` and `modules/core/device_kernels`: the operation identities and the fused kernels are below the layers tier. A run over several machines is [LAYERED_EXECUTION](../LAYERED_EXECUTION/README.md) | Engineer |

## Literature review

Chen et al. (2016), activation checkpointing at sublinear memory; Dao (2023), FlashAttention-2;
Esser et al. (2020), the learned-step-size gradient; Wijmans et al. (2024), chunked cross-entropy.
FP8 and FP4 formats (Micikevicius et al., 2022; Castro et al., 2025) were read and set aside.

## Design

### The items

Owners: **R** is SushiRuntime, **B** is SushiBLAS, **G** is SushiAI's graph
(the `core` tier: `modules/core/graph`, `modules/core/autograd` and the modules beneath them), **A** is SushiAI above
the graph. Size counts units, a unit being a file added or an existing file edited, tests
included: small is 1 to 3, medium 4 to 8, large more than 8.

| Id | Limit | Owner | Unblocks in SushiAI | Size | Depends on |
| --- | --- | --- | --- | --- | --- |
| R1 | Host-written memory read by a replayed plan is relied on and stated nowhere | R | G1, and what the gather offsets, the mask vectors and `StepScalars` already do | small | none |
| R2 | A run over several machines | R | Moved to [LAYERED_EXECUTION](../LAYERED_EXECUTION/README.md) | not sized | that design's phase 1 |
| B1 | A random fill fixes its seed and offset when recorded | B | Dropout (G1) | medium | R1 |
| B2 | Row gather goes through a sparse product: int32 `r * V + label`, no bounds rule, host-filled offsets | B | Losses over integer labels of any size (G5), the embedding | large | none |
| B3 | No broadcasting: operands of one elementwise call share one shape | B | Broadcast operations in the IR (G3), shorter special forms (G4) | large | none |
| B4 | Upsampling is nearest only | B | A bilinear segmentation head (G7) | medium | none |
| B5 | No index of the maximum along an axis | B | Segmentation metrics without `R * C` host reads (G10) | small | none |
| B6 | GELU is the tanh approximation only | B | A model trained with the error-function form | small | none |
| B7 | Tensor creation under concurrent calls is not stated or tested | B | The loader on threads (A8) | small | none |
| B8 | Host access to a Shared tensor between executions is not stated or tested | B | The same as R1, at the level SushiAI calls | small | R1 |
| B9 | No mask of the k largest of each row | B | The gate of a mixture in one node (G11) | small | none |
| G1 | A lowering row cannot run host work before each replay; the IR has no random operation. Written with a host-drawn mask; the device fill waits on B1 | G | `NN::Dropout` (A11) | large | B1 |
| G2 | No square root, logarithm or power in the IR | G | Compositions that need them; a reciprocal root is a power | medium | none; now |
| G3 | `add`, `sub`, `mul`, `div` take equal shapes | G | The position table, a fed mask, the key and value cache's scores | medium | B3 |
| G4 | Special forms spell a broadcast with ones vectors, rank-4 views and `[N, C]` scratch | G | Fewer tasks in layer normalisation, log-softmax and its gradient | medium | B3, a measurement |
| G5 | A loss over labels builds `r * V + label`; `N * T * V` and `N * H * W * C` must fit in int32 | G | Next-token and per-pixel cross entropy at any batch size | large | B2 |
| G6 | `K_SCATTER_ADD_ROWS` has no backward rule | G | Dice without the `R * C` one-hot leaf | medium | none; now |
| G7 | `K_UPSAMPLE2D` is nearest | G | `SegmentHead` with class boundaries finer than its scale | medium | B4 |
| G8 | The masked score becomes minus infinity in half precision | G | Attention under `MixedPrecisionPolicy` | small | none; now |
| G9 | Whether a step made of recorders alone compiles is not pinned | G | The update step of gradient accumulation (A2) | small | none; now |
| G10 | No argmax in the IR | G | `measure_segmentation` reading `R` indices | medium | B5 |
| G11 | No top-k or row maximum in the IR; spelled as a pooling window, an upsample, a comparison and a select, 4 nodes a level | G | `MoEFeedForward`'s gate in one node | medium | B9 |
| A1 | The key and value cache: one fed leaf, buffer updates in training only, one trace form | A (`train`, `nn`, `language/blocks`) | Written since, on a fed `[1, T]` mask leaf and without G3; a slide still rebuilds it | done | none |
| A2 | Every replay rewrites the gradients and the update sits behind backward | A (`optim`, `train`, `config`) | `subdivisions`, `max_batches` | medium | G9 |
| A3 | The optimizer's step count was not restorable | A (`optim`, `io`) | Written since, as the run-state section of version 2 of the weight file | done | none |
| A4 | The whole-document JSON parser needed about 8 GB for a 450 MB COCO file, by estimate | A (`config`, `vision/datasets`) | Written since, as `Config::read_json_events` | done | none |
| A5 | No check of a token id against the table before a step | A (`language/training`) | A named error where B2 gives a defined zero | small | none |
| A6 | `Dataset::read` has no epoch argument | A (`data`) | Window starts redrawn at each epoch | medium | none |
| A7 | A training file named one objective | A (`train`) | Written since, as the `sum` objective | done | none |
| A8 | The loader on threads | A (`data`) | Written since, as `Data::ThreadedLoader`; B7's test still confirms what it relies on | done | B7 |
| A9 | `ParameterInit` had no normal initialiser of fixed deviation | A (`nn`) | Written since, as `ParameterInit::normal`; `Embedding` starts at 0.02 | done | none |
| A10 | The clip squares each norm, so a norm above the square root of the largest float gives a factor of 0 | A (`optim`) | Clipping of an exploded gradient | small | none |
| A11 | `Dropout` passes its input through. Written | A (`nn`) | A model that states a rate | small | G1 |
| A12 | Objectives, heads and metrics still use the forms G5, G6, G7 and G10 replace | A (`language/training`, `vision/training`, `vision/blocks`) | The limits above, in the files a user trains from | medium | G5, G6, G7, G10 |

How the reported limits map to items: dropout is B1, G1 and A11. Broadcasting and the missing
math are B3, G2, G3 and G4. Bilinear upsampling is B4 and G7. The row gather's index width,
its bounds and its host-filled offsets are B2 and G5; no device iota is asked for, because the
offsets exist only to build the sparse matrix B2 replaces. The scatter-add rule is G6. The
`[N, C]` scratch of the log-softmax gradient goes with G4. The key and value cache is A1, with
G3 for its mask. Gradient accumulation is G9 and A2 and needs no kernel: `Level1::axpy` is the
accumulate kernel (`sushiblas/modules/operations/blas/include/SushiBLAS/blas/level1.hpp:47`).
The masked score is G8. Concurrent allocation is B7, and the code already answers it (section
4, B7). Host-filled scratch is R1 and B8. The step count is A3, the JSON parser A4, several
machines R2.

Found in the source documents beyond that list: B5 with G10
(`modules/vision/training/README.md:190-195`), B6 (`docs/design/LANGUAGE/README.md:79`), A6
(`docs/design/LANGUAGE/README.md:90-91`), A7 (`docs/design/DATASETS/README.md:159-161`), A9
(`docs/backlog/README.md:255-256`) and A10 (`modules/core/optim/README.md:185-186`).

Not yet sectioned below: B9 as `TaskHandle ReductionOps::top_k_mask_along(const Tensor& t, int64_t k,
Tensor& mask)` over a rank-2 `t`, the mask of `t`'s type holding 1 at the k largest of each
row, the lowest index winning a tie. `ReductionOps::max_along` exists
(`sushiblas/modules/operations/reductions/include/SushiBLAS/reductions/reductions.hpp:158`);
a top-k, a sort and a compaction do not.

### Where the items are written

| Page | Holds |
| --- | --- |
| [RUNTIME.md](RUNTIME.md) | R1 and R2, SushiRuntime |
| [BLAS_RANDOM_AND_INDEX.md](BLAS_RANDOM_AND_INDEX.md) | The rules common to every B item, B1 and B2 |
| [BLAS_BROADCAST_AND_OPERATIONS.md](BLAS_BROADCAST_AND_OPERATIONS.md) | B3 to B8 |
| [GRAPH.md](GRAPH.md) | G1 to G10, SushiAI's graph |
| [TRAINING_GRAPH_SCALING.md](TRAINING_GRAPH_SCALING.md) | Phases 4 to 16: segment activation checkpointing, `K_SDPA`, `K_FAKE_QUANTIZE`, the fused kernels, the convolutions that read the image, Mish as one node, a forward pass in half, the mixed-precision gradient check, and the additions that wait on a SushiBLAS release |

### Set aside

| Feature | Why it is not planned |
| --- | --- |
| Uniform random and Hadamard operations | Their only users, text embedding noise and low-bit rotations, are set aside in [ADAPTATION](../ADAPTATION/README.md) |
| Sparse grouped GEMM and row compaction (B10) | Saves mixture-of-experts compute, which no vision model here uses |
| INT4 and ternary dequantising GEMM | Their users are set aside; INT8 stays |
| FP8, MXFP8, MXFP4 and NVFP4 | The RTX 3080 Ti multiplies none of them natively, so each GEMM would pay a dequantisation and return memory alone, which BF16 and packed INT8 already return |

### What the plan leaves out

- **A design for several machines.** [LAYERED_EXECUTION](../LAYERED_EXECUTION/README.md) holds it.
- **Removing a special form.** `K_LAYER_NORM`, `K_CAUSAL_MASK`, `K_BIAS_ADD` and
  `K_LOG_SOFTMAX_BACKWARD` stay as nodes. G4 changes how they lower, row by row, and only on a
  measured gain. Whether a composition from G2 and G3 could replace a node is not claimed: it
  would add IR values the memory plan has to place, and nothing here measures that.
- **Feeding a batch without two copies.** The copy grows with A1, which feeds three leaves. A
  fused log-softmax and loss are phase 8, bfloat16 is phase 6, and skipping a whole step on
  overflow is phase 1 of [TRAINING_ENGINE](../TRAINING_ENGINE/README.md).
- **A row write for the key and value cache.** B2 in [BLAS_RANDOM_AND_INDEX.md](BLAS_RANDOM_AND_INDEX.md): the copy it would save is 98 304
  elements per buffer per token.
- **A parallel `add_rows`.** B2 in [BLAS_RANDOM_AND_INDEX.md](BLAS_RANDOM_AND_INDEX.md): gated on a profile.
- **Sine and cosine in the IR.** Nothing needs them: rotary positions compute their angles on
  the host (`modules/language/blocks/include/SushiAI/language/blocks/rotary_positions.hpp`).
  SushiBLAS has both kernels; the work would be the shape of G2.
- **Restoring the random stream on resume.** A step draws its masks from its run count, which the
  run state holds (`modules/layers/io/include/SushiAI/io/run_progress.hpp`), so a resumed run draws
  the masks of an uninterrupted one and no stream position is stored.
- **A top-k node for the mixture of experts.** The router keeps the largest scores of a row with
  nodes that exist (`modules/language/blocks/source/top_scores.hpp`), and every expert runs on
  every token. Running an expert on its own rows alone is not planned.
- **Everything in the A rows** beyond the items table above. They are SushiAI's own and are
  planned in `docs/design/LANGUAGE/README.md`, `docs/design/DATASETS/README.md` and
  `docs/design/MODEL_IMPORT/README.md`.

## Phases

No item changes an existing signature of SushiBLAS or SushiRuntime. In phases 1 to 3 an item
marked **free** had no dependency on the SushiBLAS v0.4.0 migration; one marked **after** needed
the migrated tree, which the pinned tags now are.

| Id | Phase | State |
| --- | --- | --- |
| 1 | Items: R1 (free); B7, B8 (after); G2, G6, G8, G9 (written now). Done when: `sr build` and `sr test` pass with the R1 test, `sb build` and `sb test --suite unit` with the B7 and B8 tests, and SushiAI's `sa test --suite unit` passes the gradient checks of G2 and G6, the half-precision mask test of G8 and the recorder-only step of G9 | verified |
| 2 | Items: B1, B4, B5, B6 (after); then G1, G7, G10, A11. Done when: a tagged SushiBLAS release is pinned in `cli/sushistack.deps.toml`, a dropout step draws two different masks from one compile, a bilinear head passes the one-batch overfit test of segmentation and `measure_segmentation` equals its host form | verified |
| 3 | Items: B2, B3 (after); then G5, G3, G4, A12. Done when: the next-token and per-pixel losses and gradients equal their current values within their tests' tolerances with the int32 refusals removed, the two benchmarks of B2 and B3 are recorded on the RTX 3080 Ti, and each re-lowering of G4 lands with its before and after timing. Missing: the timings of the G4 re-lowerings | building |
| 4 | Segment activation checkpointing (`Graph::checkpoint_segments`) that replays the same random draws. Done when: a 12-block checkpointed transformer matches the uncheckpointed gradients and cuts `MemoryPlan::arena_bytes()` by at least 50 % | planned |
| 5 | `K_SDPA` and `K_SDPA_BACKWARD` with the composed reference lowering and the seam a tiled kernel replaces. Done when: the node's output and gradient equal the composition of the nodes attention lowers to today | planned |
| 6 | BFloat16 from a tagged SushiBLAS release (B-109): the type, the `bfloat16` preset of `MixedPrecisionPolicy` and stochastic weight rounding for an update without a float32 master. Done when: the pinned tag builds and a bf16 step trains with the loss scale fixed at 1 | planned |
| 7 | `K_FAKE_QUANTIZE` with a straight-through gradient. Done when: its forward equals a host rounding reference and its gradient check passes inside and outside the clamp range | verified |
| 8 | Fused loss kernels: `K_FUSED_LOG_SOFTMAX_NLL` (B-106, B-107) and the chunked cross entropy over row chunks. Done when: each equals the unfused loss and gradient within tolerance and the chunked form's peak arena is measured | planned |
| 9 | Fused batch normalisation (B-218): one forward and one backward task for `K_BATCHNORM2D`. Done when: the fused step equals the three-task form within tolerance and its YOLOv4 step time is measured. Each pass records two tasks, with or without the SiLU or the leaky ReLU behind it. A YOLOv4 step at batch 4 and 608 pixels takes 195 ms in SushiRuntime on the RTX 3080 Ti; the four-task form was recorded at 486 ms, with neither batch nor input size | verified |
| 10 | Fused layer kernels behind `FusionSelector`: `K_GEMM_BIAS_SILU`, `K_FUSED_SWIGLU`, `K_FUSED_RMS_NORM` and `K_FUSED_ROPE`. Done when: each equals its unfused form and lands with its before and after timing | planned |
| 11 | Mixed-precision gradient check (B-205). Done when: `gradcheck_mixed_precision` compares the half-precision backward of a graph with float64 differences within a derived tolerance | planned |
| 12 | A tiled attention kernel from a tagged SushiBLAS release behind `K_SDPA`. Done when: the pinned tag builds and the tiled lane equals the composed lane on a sequence longer than one tile | planned |
| 13 | Packed INT8 dequantising GEMM from a tagged SushiBLAS release. Done when: the pinned tag builds and a packed linear layer equals its float form within the quantisation step | planned |
| 14 | Convolutions and their gradients as nodes that read the image, on the convolution calls of a tagged SushiBLAS release. Done when: the pinned tag builds, the fused step equals the traced one within tolerance, and a YOLOv8n step at batch 16 and 640 pixels spends at most 77 ms in SushiRuntime | building |
| 15 | Mish and its gradient as one node each, fused into a convolution and a batch normalisation. Done when: the fused step equals the traced one within tolerance, and a YOLOv4 pass over one image of 608 pixels takes at most 16 ms in FP32 on the RTX 3080 Ti | built |
| 16 | A forward pass in half, `sushiai inference --precision fp16`. Done when: the mAP of YOLOv8n over COCO128 lies within 0.002 of FP32, and on the RTX 3080 Ti its pass over 16 images of 640 pixels takes at most 0.8 of the FP32 time | built |

Phases 2 and 3 do not depend on each other and may swap. Inside a phase the B items are
independent of one another. Rule 4 of the `api-stability` skill holds: SushiAI consumes a phase
only from a SushiBLAS tag, never from a branch.

### Work

<!-- work:begin -->
No open work.
<!-- work:end -->

## Open questions

None.
