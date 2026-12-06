# tests/core/graph/test_lowering/test_convolution.cpp


Suites: `Small_ConvolutionTasks`, `Small_ConvolutionValues`, `Medium_ConvolutionValues`.

Every case traces `conv2d` without bias over a `[2, 4, 5, 3]` image with four filters, the loss
`sum(y * readout)` as a `[1, n] x [n, 1]` matmul, and the gradients of the image and the weight.
The image is a parameter so that its gradient, and with it the col2im, is traced. Element i of
the image is `1.5 sin(0.7 i)`, of the `[4, k, k, 3]` weight `0.4 cos(0.31 i)`, and of the loss
weights `cos(0.3 i)`; the output gradient equals the loss weights.

Three kinds: a 1x1 window of stride 1 without padding, a 3x3 window of stride 1 with one zero on
each side (output `[2, 4, 5, 4]`), and a 3x3 window of stride 2 with one zero on each side
(output `[2, 2, 3, 4]`). Each runs in two column modes: `Stored`, where no pass runs and the
weight gradient reads the forward column matrix, and `Recomputed`, where `rematerialise_im2col`
runs after differentiation, as `GraphOptions::rematerialise` does by default.

The `Small_` cases run on a `HostExecutionBackend`, whose tasks run the reference path of each
SushiBLAS operation on the host and keep the origin `<node id>:<operation>` of each task.

## TheStepRecordsTheIm2colAndCol2imTasksOfItsKindAndMode

The tasks whose origin names `sushiai.im2col` and `sushiai.col2im`, counted over the whole step:

| Kind | Mode | im2col | col2im |
| --- | --- | --- | --- |
| 1x1 stride 1 | either | 0 | 0 |
| 3x3 stride 1 | Stored | 1 | 1 |
| 3x3 stride 1 | Recomputed | 2 | 1 |
| 3x3 stride 2 | Stored | 1 | 1 |
| 3x3 stride 2 | Recomputed | 2 | 1 |

The 1x1 kind reads the image as its column matrix, a reshape; the recomputed mode adds one
im2col in front of the weight-gradient matmul.

## TheHostPathGivesTheDirectConvolution

In FLOAT64 on the host, for every kind in both modes, y, dx and dw lie within 4096 unit
roundoffs of double of the oracle: the direct sum over the window, with zeros outside the image,
computed in double in the test. A result sums at most 40 products whose magnitudes sum to at most
60, so any order of summation errs by at most 2400 unit roundoffs; 4096 is the next power of two.

## TheDeviceGivesTheDirectConvolutionFromStoredColumns

In FLOAT32 on the device, for every kind in the stored mode, y, dx and dw lie within 4096 unit
roundoffs of float of the same oracle; rounding the inputs to float adds at most 120 unit
roundoffs to the 2400.
