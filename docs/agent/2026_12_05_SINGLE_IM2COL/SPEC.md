# Single im2col per convolution: specification

**Status:** Open — read, designed, tests written and syntax-checked on 2026-12-05; the
`sa` training program's column mode waits for the owner (Interface needs).

Backlog entry B-219. A convolution lowers to IM2COL and MATMUL. In a training step built with
the default `Train::GraphOptions`, `rematerialise_im2col` clones the IM2COL in front of the
weight-gradient MATMUL, so a windowed convolution records im2col twice. This work states what
each kind records, where the forward columns already live, and the one line that turns reuse on.

## The present lowering

Read from `GraphBuilder::conv2d_with_extents` (`modules/core/graph/source/builder.cpp:1165`),
`matmul_backward` (`modules/core/autograd/source/rules/linalg.cpp:36`), `im2col_backward`
(`modules/core/autograd/source/rules/spatial.cpp:109`), the rows `lower_im2col`,
`lower_col2im` (`lowering/spatial.cpp:86`, `:104`), `lower_matmul` (`lowering/matmul.cpp:45`),
`lower_reshape` (`lowering/shape.cpp:72`) and `rematerialise_im2col`
(`modules/core/graph/source/rematerialise.cpp:76`).

A convolution without bias, both gradients traced. MATMUL, IM2COL and COL2IM record one task
each; a RESHAPE records none when the memory plan makes its result a view of its operand, and
one copy otherwise. A bias adds BIAS_ADD to the forward and SUM_ROWS to the backward, one task
each.

| Kind | Pass | Nodes | im2col | col2im |
| --- | --- | --- | --- | --- |
| 3x3 stride 1 | Forward | IM2COL, RESHAPE of the weight, MATMUL `cols * W^T`, RESHAPE to NHWC | 1 | 0 |
| 3x3 stride 1 | Weight gradient, rematerialised | IM2COL (the clone), MATMUL `dY^T * cols`, RESHAPE | 1 | 0 |
| 3x3 stride 1 | Weight gradient, stored | MATMUL `dY^T * cols` reading the forward columns, RESHAPE | 0 | 0 |
| 3x3 stride 1 | Input gradient | MATMUL `dY * W`, COL2IM | 0 | 1 |
| 3x3 stride 2 | All three | as 3x3 stride 1; only the window attributes differ | as above | as above |
| 1x1 stride 1 | Forward | RESHAPE of the image to `[N*H*W, C]`, RESHAPE of the weight, MATMUL, RESHAPE | 0 | 0 |
| 1x1 stride 1 | Weight gradient | MATMUL `dY^T * x` reading the reshaped image, RESHAPE | 0 | 0 |
| 1x1 stride 1 | Input gradient | MATMUL `dY * W`, RESHAPE back to the image | 0 | 0 |

Per windowed convolution a step records two im2col tasks when rematerialised and one when the
columns are stored; a 1x1 stride-1 unpadded convolution records none in either mode.

## The 1x1 convolution

It already skips im2col. `conv2d_with_extents` emits a RESHAPE of the image in place of IM2COL
when `is_pointwise(g)` holds (1x1 window, unit stride and dilation, no padding) and the output
keeps the input's extents (`builder.cpp:1143-1209`). No IM2COL node exists, so neither
`lower_im2col` nor the rematerialisation pass sees it. The choice is made where the convolution
is emitted, by meaning; no branch sits in a lowering row or a kernel call. Darknet's
`size=1 pad=1` reads as padding `size / 2 = 0` (`darknet_layer_convolutional.cpp:124`), so a
Darknet 1x1 layer takes this path.

YOLOv4's 1x1 layers were not counted: `yolov4.cfg` is not in this checkout. The importer tests
read it from `SA_REFERENCE_DATA_DIR`, which is unset here; `test_yolov4.cpp` carries only a
compact 64x64 cfg with YOLOv4's layer kinds.

## Where the forward columns live

The column matrix is a value of the graph: the output of the IM2COL node, declared
`Lifetime::Activation` with the name `cols` (`builder.cpp:1090`). The weight-gradient MATMUL
reads that value, because `matmul_backward` builds `dB = dC^T * A` from the forward operand `A`.
`MemoryPlan` gives an Activation buffer one live range from its first write to the last node
that reads it (`memory_plan.cpp:215-250`), so the columns stay allocated until the weight
gradient and no longer. No side cache and no new owner are needed: with the pass off, the graph
already reuses the forward columns.

`rematerialise_im2col` is what removes the reuse. It demotes the forward value to
`Lifetime::Scratch`, clones IM2COL in front of the second reader, and points the later readers at
the clone.

## The seam

Two public options already choose the mode, both on by default:

- `Train::GraphOptions::rematerialise` (`modules/layers/train/include/SushiAI/train/steps.hpp:85`),
  read by `run_passes` (`steps.cpp:110`) for every training, probe and evaluation graph.
- `Eager::ProgramOptions::rematerialise`
  (`modules/core/eager/include/SushiAI/eager/region_program.hpp:61`), read per region by
  `compile_region` (`region_program.cpp:122`).

A library caller turns reuse on with `options.rematerialise = false;`. The `sa` training program
builds its options in `applications/programs/source/training_setup.cpp:141-143` and leaves the
default, so its YOLOv4 step rematerialises. Setting the field there is one line, but it raises
the program's peak memory by the bytes below, and no training-file key lets the user choose.

## Cost in bytes

A column matrix holds `N * out_h * out_w` rows of `k_h * k_w * C_in` elements.

With the geometry of Darknet's published `yolov4.cfg` (not in this checkout, so this is derived
from the published layer list and needs checking against the file), at batch 8 and 608x608 in
FLOAT32, the largest are layer 1 (3x3, stride 2, 32 to 64 channels, output 304x304) and the
first residual 3x3 (32 to 64 channels at 304x304): `8 * 304 * 304 = 739 328` rows of
`9 * 32 = 288` elements, 212 926 464 elements, 851 705 856 bytes (812.25 MiB) each. Layer 0
(3x3, stride 1, 3 to 32 channels at 608x608) holds `2 957 312 * 27` elements, 319 389 696 bytes.
FLOAT16 halves each.

In the stored mode every windowed convolution's columns are live at the turn from the forward
to the backward pass, so the step's added peak is about the sum over its windowed convolutions.
That sum needs the cfg and was not computed.

## Interface needs

The memory cost makes the mode the user's choice in the `sa` training program. Proposed, for the
owner to rule on:

- A training-file key, `keep_columns = true` in the training section, which sets
  `graph_options.rematerialise = false` in `TrainingSetup`. It changes a persistent format
  (`file-formats`), so it waits.
- The alternative, flipping the default of `GraphOptions::rematerialise` to false, changes the
  behaviour of a public option for every caller (`api-stability`); not recommended.

Until one is ruled, B-219's second condition, the YOLOv4 step's im2col count halving, holds only
for a caller that sets the option.
