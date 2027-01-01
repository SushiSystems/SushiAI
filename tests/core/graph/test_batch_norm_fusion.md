# tests/core/graph/test_batch_norm_fusion.cpp

Suites: `Small_BatchNormFusion`, with one row for a SiLU, one for a Mish and one for a leaky ReLU
of slope 0.25.

The file covers `Graph::fuse_batch_norms`. Each case traces BATCHNORM2D over a [2, 3, 5, 4] image and
the activation behind it with `GraphBuilder`, and reads the nodes the pass leaves. No device is
needed. What the fused nodes compute is tested in `test_lowering/test_batch_norm_activation.cpp`.

## ANormAndItsActivationAndTheirGradientsBecomeTwoNodes

The two gradients are written as the backward pass writes them: a SiLU's and a Mish's read the image of the
normalisation, a leaky ReLU's its own result. Two nodes remain. The forward writes the activated image
and the three statistics; the backward reads the gradient of the activated image, the input, the
scales, the shifts and two statistics. Both hold the slope in slot 1.

## ANormWithNoGradientTakesItsActivation

An evaluation graph whose normalisation is not folded has no gradient to fuse.

## ANormWhoseImageIsObservedStays

The image of the normalisation is read from outside the graph, so it must still be written.

## ANormWhoseImageAnotherNodeReadsStays

An ADD reads the image beside the activation, so both nodes stay.
