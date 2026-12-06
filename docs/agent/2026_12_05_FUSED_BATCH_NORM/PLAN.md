# Fused batch norm: plan

**Status:** Open — T1 to T4 written and syntax-checked on 2026-12-05; the build, the test run and
the YOLOv4 step time are the orchestrator's.

The specification is `SPEC.md` beside this file.

## Decisions

| Id | Decision | Reason |
| --- | --- | --- |
| D1 | The two existing rows, `lower_batchnorm2d` and `lower_batchnorm2d_backward`, get new bodies. No fused node kind, no fusion catalog entry and no selector branch. | BATCHNORM2D is already one node with one row; the fusion pass rewrites chains of nodes, and there is no chain here. A second form beside the old one would be a branch inside the row. |
| D2 | Only Dispatch seams and `IndexOps::for_each` are used: no `record_pair` and no `Reduce::reduce_segments` from SushiAI. | SushiBLAS records and launches kernels; SushiAI hands it functors. A task body written in SushiAI would move a kernel shape out of the library that owns it. |
| D3 | The folds and the broadcast record under `Ops::K_BATCHNORM2D`; the `for_each` tasks carry the names `sushiai.batchnorm2d.apply`, `sushiai.batchnorm2d_backward.product` and `sushiai.batchnorm2d_backward.dx`. | No new identity, so `K_ALL` and `K_UNLOWERED` stay as they are. |
| D4 | The scratch rules `request_batchnorm2d_scratch` and `request_batchnorm2d_backward_scratch` are removed and the two rows carry none. | The forward holds its squares in y and the backward its product in dx, as the present rows already did for one of their buffers; nothing else is written before it is read. |

## Tasks

Hierarchy: the lowering rows first, their table next, the tests last.

| Task | Files | Done when |
| --- | --- | --- |
| T1 Forward row | `modules/core/graph/source/lowering/norm.cpp` | `lower_batchnorm2d` records four tasks and calls `context.count(4)` |
| T2 Backward row | same file | `lower_batchnorm2d_backward` records four tasks and calls `context.count(4)` |
| T3 Table | `modules/core/graph/include/SushiAI/graph/lowering/norm.hpp`, `tests/core/graph/lowering/test_norm.{cpp,md}`, `tests/layers/umbrella/test_SushiAI/compile_noexcept_surface.cpp` | the two rows name no scratch rule and no file names the removed functions |
| T4 Tests | `tests/core/graph/test_lowering/test_batch_norm.{cpp,md}`, `tests/core/graph/test_lowering/README.md`, `tests/core/graph/CMakeLists.txt` | the five cases below are listed in the CMake `SOURCES` and syntax-check |

The build and the test run come once, after T4.

## Expected results

| Case | Promise |
| --- | --- |
| `Small_FusedBatchNorm.TheForwardRecordsFourTasks` | On the host backend the forward node's origin labels four tasks |
| `Small_FusedBatchNorm.TheBackwardRecordsFourTasks` | On the host backend the gradient node's origin labels four tasks |
| `Small_FusedBatchNorm.TheHostPathMatchesTheUnfusedComputation` | FLOAT64 on the host backend: y, mean, inv_std, variance, dx, dgamma and dbeta within 2^-30 relative of a double computation written in the test |
| `Medium_FusedBatchNorm.TheDeviceMatchesTheUnfusedComputation` | FLOAT32 on the device: the same seven values within 256 unit roundoffs of float relative, 32 absolute |
| `Small_NormRow.*`, `Small_NormLowerings.TheTableHoldsExactlyTheRowsTheHeaderNames` | Both batch-norm rows name no scratch rule |

Expected task counts per batch-norm layer in training: 4 forward and 4 backward, against 14 and
15: a step records 21 fewer tasks per batch-norm layer. The number of batch-norm layers of the
YOLOv4 step was not counted here; no model file is in this checkout. No time is claimed: nothing
was run.

## Documentation

| Page | Lines |
| --- | --- |
| `tests/core/graph/lowering/test_norm.md` | the scratch-rule sentences and the three removed cases |
| `tests/core/graph/test_lowering/README.md` | one row for `test_batch_norm.cpp` |
| `tests/core/graph/test_lowering/test_batch_norm.md` | new |

`docs/CONTRIBUTING.md`, `docs/reference/CHANGELOG.md` and the design topic are the
orchestrator's.
