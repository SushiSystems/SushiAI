# tests/core/graph/test_lowering/test_batch_norm_activation.cpp

Suites: `Small_BatchNormActivation`, `Medium_BatchNormActivation`, each with one row for a SiLU, one for a Mish and
one for a leaky ReLU of slope 0.125.

Each case traces BATCHNORM2D, the activation and both gradients over a [2, 40, 40, 20] image, fuses
them with `Graph::fuse_batch_norms` and compares what the two nodes write: the activated image, the
mean, inv_std and the variance of each channel, dx, dgamma and dbeta. Channel c lies near c - 10, so a
mean is up to seven times its deviation. A channel holds 3200 values, enough for a device to fold it in
parts.

The oracle is the definition of the unfused operations, computed in double in the test. A value is
bounded by the largest value of its tensor times 256 unit roundoffs of float, or 4096 of double.

## TheHostKernelsMatchTheDefinition

The reference path of the kernels in FLOAT64, on a `HostExecutionBackend`.

## TheHostRulesMatchTheDefinition

The rules `HostEvaluator` has for the two nodes, in double.

## TheDeviceMatchesTheDefinition

The kernels in FLOAT32 on the device.
