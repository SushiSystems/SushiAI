# tests/layers/io/test_adapter_checkpoint.cpp

Suites: `Medium_AdapterCheckpoint`.

Tests `io/adapter_checkpoint.hpp` on a model of one convolution and one linear layer, each with
a rank-2 LoRA pair.

## AMergedFileReproducesTheAdaptedModel

The model with LoRA pairs is run, its adapters merged and its base entries saved. A plain model
loads the file and its output is within 1e-5 of the adapted one.

## AMergedDoraFileReproducesTheAdaptedModel

The same with DoRA, whose merge also rescales each output to its magnitude.

## ABaseFileLoadsIntoAnAdaptedModel

A plain weight file loads into an adapted model, whose zero up matrices give the plain output.
The same file is refused as an adapter file.

## AnAdapterFileHoldsTheAdaptersAlone

The adapter file loads into another adapted state, is refused as a whole model, and a model
without adapters writes no adapter file.
