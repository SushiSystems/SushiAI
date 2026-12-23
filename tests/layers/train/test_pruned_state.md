# tests/layers/train/test_pruned_state.cpp

Suite: `Medium_PrunedState`.

Tests `Train::copy_kept_state`. `spec_model.hpp` builds a model file's graph and state.

## KeepsTheProducersRowsAndTheConsumersColumns

Keeping channels 1 and 2 keeps those rows of the producer and those columns of the consumer.

## DroppingSilentChannelsLeavesTheOutput

A convolution chain whose dropped filters write zero computes the same output after it is narrowed.
