# tests/layers/train/test_batch_feed.cpp

Suite: `Medium_BatchFeed`.

Tests `Train::feed_batch` over a classifier graph of four samples of six features.

## WritesTheInputsAndTheTargets

The input leaf holds the batch's inputs and each target row names one class.

## RefusesInputsOfAnotherShape

Inputs of five features are refused as Incompatible.
