# tests/vision/blocks/test_token_feed_forward.cpp

Suites: `Small_BlockTokenFeedForward`. Runs on `Graph::HostEvaluator`.

Tests `TokenFeedForward`'s two kinds.

## TheGeluKindIsGeluBetweenItsTwoLayers

Identity weights leave the tanh form of GELU of each input, within 1e-6.

## TheSwiGluKindHoldsAGateAndTwoLayers

The SwiGLU kind lists the gate, up and down weights and biases.
