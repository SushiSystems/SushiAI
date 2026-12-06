# Fused batch norm: specification

**Status:** Open — implemented and syntax-checked on 2026-12-05; the orchestrator builds, runs the
tests and the YOLOv4 profile.
**Designs:** GRAPH_CAPABILITIES

Backlog entry B-218. The YOLOv4 step replays 5302 tasks; a batch-norm layer in training records
14 forward and 15 backward tasks (`modules/core/graph/source/lowering/norm.cpp`). This work cuts
those counts with what the pinned SushiBLAS package already offers, and states what SushiBLAS
must add for the two-task target.

## The present lowering

Shape classes: `X` is the `[N, H, W, C]` input or a tensor of its size, `R` the `[N*H*W, C]`
rank-2 view of one, `C` a per-channel vector.

| Pass | Tasks | SushiBLAS operations, in order |
| --- | --- | --- |
| Forward | 14 | `sum_along` R→C, `scal` C, `copy` C, `scal` C, `channel_affine` X, `mul` X, `sum_along` R→C, `scal` C, `copy` C, `axpy` C, `sqrt` C, `reciprocal` C, `mul` C, `channel_affine` X |
| Backward | 15 | `mul` C, `scal` C, `channel_affine` X, `sum_along` R→C, `mul` X, `sum_along` R→C, `mul` C, `mul` C, `scal` C, `mul` C, `scal` C, `constant` C, `channel_affine` X, `channel_affine` X, `axpy` X |

## What exists

- `Dispatch::execute_folding_axis_reduction` folds each column of a rank-2 tensor with a caller's
  transform and finalize, in one task. The transform sees one element and not its column, so a
  fold cannot centre each column on its own mean.
- `Dispatch::execute_broadcast` writes one tensor from one full-size operand and up to four
  per-channel vectors, in one task.
- `IndexOps::for_each` runs a caller's functor once per index with declared reads and writes, in
  one task, on the host under `ForceReference` and on the device otherwise. The functor sees the
  index, so it reads several full-size operands and the vectors of a channel.
- No operation folds two statistics per column in one task, nor a centred fold over columns.
  `CentredReductionDispatch` does the centred fold over a whole tensor only.

## The new lowering

| Pass | Tasks | Operations |
| --- | --- | --- |
| Forward | 4 | channel mean of x (axis fold, R→C); squared deviation into y (broadcast, X); channel mean of the squares into variance (axis fold, R→C); normalise, scale and shift into y and inv_std into its vector (`for_each`, X) |
| Backward | 4 | `sum_along` of dy into dbeta (R→C); dy times the normalised x into dx (`for_each`, X); `sum_along` of that into dgamma (R→C); dx (`for_each`, X) |

Passes over a full-size tensor fall from 8 to 6 in the forward and from 14 to 8 in the
backward, counted as one per full-size read or write. Neither pass leases scratch any more, so
both scratch rules are gone. The host evaluator's rule (`host_evaluation/norm.cpp`) is unchanged.

## Agreement with the present lowering

- The squared deviation, the normalisation and the gradient formula keep the present order of
  operations in the element type, so a device that rounds the two the same way gives the same
  bits.
- The two means divide the compensated sum by the count in the accumulation type; the present
  lowering multiplies by the reciprocal after narrowing. The results agree to one rounding of
  the element type.
- The tests hold the stated tolerances against a computation in double written in the test.

## Interface needs (SushiBLAS)

Reaching two tasks per pass needs a fold that sees its column:

```cpp
// SushiBLAS/reductions/dispatch.hpp
template<template<typename> class Accum, std::size_t K, typename Term, typename Finalize>
TaskHandle execute_multi_axis_reduction(TaskRecorder& recorder, const Tensor& t, int axis,
                                        const std::array<Tensor*, K>& results,
                                        const char* name, SushiRuntime::OperationID op_id,
                                        Term term, Finalize finalize);
```

`term(column, k, element)` returns the k-th term of an element of a column, and
`finalize(column, k, value, n)` the k-th result. With it the forward records one task for the
mean, the variance and inv_std (two fixed-order stages inside one task, as
`CentredReductionDispatch` does), and the backward one task for dbeta and dgamma. The forward
and the backward are then two tasks each.

## Mish

Mish is three graph nodes (`softplus`, `tanh`, `mul`, `modules/layers/nn/source/mish.cpp`) and
not one lowering row, so it is a different seam: an operation identity `K_MISH` with its
gradient, a builder call, an autograd rule, two lowering rows over `execute_unary_inplace`-style
functors and a host evaluator rule. Not done here.
