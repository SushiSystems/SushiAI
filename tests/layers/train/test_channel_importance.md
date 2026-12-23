# tests/layers/train/test_channel_importance.cpp

Suite: `Small_ChannelImportance`.

Tests the channel scores of `channel_importance.hpp`.

## TheNormOfEachSliceRanksTheChannels

Each channel scores the Euclidean norm of its slice.

## TaylorAddsTheSizeOfEachSlicesChange

Each call adds the size of each slice's sum of weight times gradient.
