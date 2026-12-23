# tests/applications/programs/source/test_adapter_merge.cpp

Suites: `Medium_AdapterMerge`.

Tests `applications/programs/source/adapter_merge.hpp` on a model of one linear layer with a
rank-2 LoRA pair, on the host.

## WritesTheBaseWeightPlusTheAdapterProduct

The base file and the adapter file are merged; the written weight is `W + B A`, `alpha` being
the rank, and the report counts the two records of the plain model.

## KeepsAnExistingOutputUnlessForced

An existing output is refused, naming `--force`, and replaced when the request says so.

## RefusesATrainingFileWithoutAdapters

A training file without `adapters` is refused.
