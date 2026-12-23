# tests/vision/blocks/test_global_response_norm.cpp

Suites: `Small_BlockGlobalResponseNorm`. Runs on `Graph::HostEvaluator`.

Tests `GlobalResponseNorm`.

## EachChannelIsScaledByItsShareOfTheNorm

The output is gain * x * n / mean(n) + shift + x, with n the L2 norm of each channel over
the map, computed here in the test, within 1e-12.
