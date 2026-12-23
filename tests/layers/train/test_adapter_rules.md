# tests/layers/train/test_adapter_rules.cpp

Suites: `Small_AdapterRules`.

Tests `train/adapter_rules.hpp` on a model of two linear layers.

## AlphaIsTheRankAndTheRatioOneUnlessStated

A block with a rank and no alpha gives alpha = rank and ratio 1.

## RefusesABlockNoRunCanUse

An unknown key, an unknown type, no target and a ratio below 1 are refused.

## OnlyTheNamedLayerTakesAnAdapter

A target of one layer name attaches there alone; a target naming nothing fails.

## TheBaseFreezeLeavesTheAdaptersTrainable

After the freeze the four LoRA matrices train and nothing else does.
