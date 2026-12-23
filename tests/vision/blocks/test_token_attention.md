# tests/vision/blocks/test_token_attention.cpp

Suites: `Small_BlockTokenAttention`. Runs on `Graph::HostEvaluator`.

Tests `TokenAttention` and `check_token_heads`.

## EachHeadAttendsOverItsOwnChannels

With identity projections and no positions, each of two heads of width 2 is
softmax(q q^T / sqrt(2)) q over its own channels, computed here in the test, within 1e-12.

## AHeadCountThatDoesNotDivideTheWidthIsRefused

Six channels in four heads fail with `InvalidDescription`.
