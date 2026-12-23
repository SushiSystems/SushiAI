# tests/layers/train/test_structured_pruner.cpp

Suite: `Small_StructuredPruner`.

Tests `Train::keep_channels` and `Train::narrow_model`.

## KeepsTheHighestScoringChannels

Half of four channels keeps the two highest, in ascending order.

## KeepsAtLeastOneChannel

A share of 0.99 keeps the highest channel.

## RefusesAShareOrScoresItCannotUse

A share of 1 and scores of another length are refused.

## NarrowsTheProducerAlone

The producer's units are what it keeps; the consumer's stay.
