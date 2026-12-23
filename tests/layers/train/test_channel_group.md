# tests/layers/train/test_channel_group.cpp

Suite: `Small_ChannelGroup`.

Tests `Train::find_channel_groups` over model files.

## ALinearChainGroupsEachHiddenRow

Each hidden linear row is a group; the published row is not.

## AFlattenedMapRepeatsEachChannel

A linear row after a flattened 2x2 map reads each channel four times.

## ARowReadTwiceAndAGroupedConvolutionKeepTheirWidth

A row two rows read and a grouped convolution form no group.
