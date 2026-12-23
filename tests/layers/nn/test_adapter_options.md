# tests/layers/nn/test_adapter_options.cpp

Suites: `Small_AdapterOptions`.

Tests `NN::AdapterOptions` and `NN::check_adapter_options`.

## TheScaleDividesAlphaByTheRankOrItsRoot

Rank 16 and alpha 32 give 2, and 8 when rank stabilised.

## RefusesNumbersNoAdapterCanUse

A rank of 0, an alpha of 0 and a drop rate of 1 are refused.
