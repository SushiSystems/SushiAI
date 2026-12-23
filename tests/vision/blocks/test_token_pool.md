# tests/vision/blocks/test_token_pool.cpp

Suites: `Small_BlockTokenPool`. Runs on `Graph::HostEvaluator`.

Tests `TokenPool`.

## TheMeanLeavesTheRegistersOut

Over three two-wide tokens with one register, the mean of the last two is 2 and 3.

## TheShapeIsTheTokenWidth

[5, 8] maps to [8]; a sequence that holds only its register is refused.
