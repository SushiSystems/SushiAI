# tests/layers/nn/test_logit_scale.cpp

Suites: `Medium_LogitScale`, `Small_LogitScale`.

Tests `NN::LogitScale` and `NN::make_logit_scale_node`.

## EveryRowHoldsTheScaleAndTheBias

With `log_scale` at ln 10 and `bias` at -2 the two outputs hold 10 and -2 in each of three rows.

## RefusesAScaleOfZeroAndAnUnknownKey

`init_scale` 0 and an unknown key `scale` are refused.
