# tests/core/graph/test_lowering/test_batch_norm.cpp


Suites: `Small_FusedBatchNorm`, `Medium_FusedBatchNorm`.

Every case traces BATCHNORM2D with epsilon 1e-5 over a `[2, 3, 5, 3]` input, so each channel is
folded over 30 values, and BATCHNORM2D_BACKWARD over it. Element i of the input is
`10 * (i mod 3) + 3 * sin(0.7 i)`, so the three channels sit near 0, 10 and 20; element i of the
output gradient is `cos(0.3 i)`. The scales are 1.5, -0.5 and 2, the shifts 0.25, 1 and -3.

The oracle is the unfused definition, computed in double in the test: the channel mean, the
biased variance, `x_hat = (x - mean) * inv_std`, `y = gamma * x_hat + beta`, `dbeta = sum(dy)`,
`dgamma = sum(dy * x_hat)` and `dx = gamma * inv_std * (dy - (dbeta + x_hat * dgamma) / 30)`.

The `Small_` cases run on a `HostExecutionBackend`, whose tasks run the reference path of each
SushiBLAS operation on the host and keep the origin `<node id>:<operation>` of each task.

## TheForwardRecordsTwoTasks

The forward node's origin labels two tasks: the pass that folds the statistics of each channel, and
the normalisation.

## TheBackwardRecordsTwoTasks

The gradient node's origin labels two tasks: the pass that folds dbeta and dgamma, and dx.

## TheHostPathMatchesTheUnfusedComputation

In FLOAT64 on the host, y, the mean, inv_std, the variance, dx, dgamma and dbeta each lie within
16384 unit roundoffs of double plus 2^24 relative of the oracle.

## TheDeviceMatchesTheUnfusedComputation

In FLOAT32 on the device, the same seven values lie within 1024 unit roundoffs of float plus 256
relative of the oracle.

## AMeanFarAboveTheDeviationKeepsTheVariance

Channel values alternate around 1024 by 1, 1/2 and 1/4, so the variances are 1, 1/4 and 1/16. On the
device in FLOAT32 the means and the variances lie within 4 unit roundoffs. A fold that kept the sum of
squares in one float would lose about 20 of its 24 bits here.
