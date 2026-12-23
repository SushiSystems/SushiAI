# tests/layers/train/test_value_histogram.cpp

Suite: `Small_ValueHistogram`.

## KeepsTheExtremesOfEveryBatch

A batch of 0 to 10 and one of -30 to 4 give a min-max range of -30 to 10 over 46 counted values.

## APercentileLeavesTheOutliersOut

The values 0 to 999 and one at 100000 are counted. The 99th percentile range ends near 990, within
one bin of 48.8.
