# Single im2col per convolution: plan

**Status:** Open — T1 and T2 done and syntax-checked on 2026-12-05; T3 waits for the owner; the
build and the test run are the orchestrator's.

The specification is `SPEC.md` beside this file.

## Decisions

| Id | Decision | Reason |
| --- | --- | --- |
| D1 | No new pass, node kind or cache. The forward IM2COL output is the column buffer's owner, and the memory plan's live range carries it to the weight gradient. | With `rematerialise_im2col` off the graph already reads the forward columns; a second mechanism would duplicate one the planner provides. |
| D2 | The 1x1 path stays where it is: `conv2d_with_extents` emits a RESHAPE in place of IM2COL. | The choice is made where the convolution is emitted, by meaning. No IM2COL node exists to lower, so no row and no kernel call branches on it. |
| D3 | The default of `GraphOptions::rematerialise` stays `true`, and the training program is not changed. | Reuse raises peak memory by the bytes in the specification; the choice belongs to the user, through an interface the owner rules on. |

## Tasks

Hierarchy: the emitter first, the tests next, the program's choice last.

| Task | Files | Done when |
| --- | --- | --- |
| T1 1x1 convolutions skip im2col | `modules/core/graph/source/builder.cpp` (read, unchanged) | the specification cites the lines that emit a RESHAPE for a 1x1 stride-1 unpadded convolution |
| T2 Tests | `tests/core/graph/test_lowering/test_convolution.{cpp,md}`, `tests/core/graph/test_lowering/README.md`, `tests/core/graph/CMakeLists.txt` | the cases below are listed in the CMake `SOURCES` and syntax-check |
| T3 The training program's mode | `applications/programs/source/training_setup.cpp` and the training-file reader | blocked: the owner rules on the key in the specification's Interface needs |

The build and the test run come once, after T2.

## Expected results

| Case | Promise |
| --- | --- |
| `Small_ConvolutionTasks.TheStepRecordsTheIm2colAndCol2imTasksOfItsKindAndMode/*` | On the host backend a step records im2col and col2im tasks 0 and 0 for a 1x1 kind in both modes, 1 and 1 for a 3x3 kind with stored columns, 2 and 1 with recomputed ones |
| `Small_ConvolutionValues.TheHostPathGivesTheDirectConvolution/*` | FLOAT64 on the host, six rows: y, dx and dw within 4096 unit roundoffs of double of a direct convolution in double |
| `Medium_ConvolutionValues.TheDeviceGivesTheDirectConvolutionFromStoredColumns/*` | FLOAT32 on the device, three kinds with stored columns: the same three values within 4096 unit roundoffs of float |

No time is claimed: nothing was run.

## Documentation

| Page | Lines |
| --- | --- |
| `tests/core/graph/test_lowering/README.md` | one row for `test_convolution.cpp` |
| `tests/core/graph/test_lowering/test_convolution.md` | new |

`docs/reference/CHANGELOG.md`, the backlog entry and the design topic are the orchestrator's.
