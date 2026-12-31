# tests/core/graph/test_lowering

The test sources kept in this folder. The suite prefix of a case gives its ctest label.

| File | Tests |
| --- | --- |
| `test_batch_norm.cpp` | Tests the task counts of the batch-normalization rows and their values against a computation in double. |
| `test_batch_norm_activation.cpp` | Tests a batch normalization that computes its activation, and its gradient, against their definition in double. |
| `test_convolution.cpp` | Tests the im2col and col2im task counts of a convolution's training step per kind and column mode, and its values against a direct convolution in double. |
| `test_hand_values.cpp` | Tests every lowered operation against values worked out by hand. |
| `test_host_values.cpp` | Tests fifteen lowerings against values computed on the host. |
