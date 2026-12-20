# tests/applications/programs/source/test_run_header_text.cpp


Suite: `Small_RunHeaderText`.

Tests `describe_update` and `learnable_scalars` of `run_header_text.hpp`, which the headers of
`sushiai train` and `sushiai lr-find` print.

## AnUpdateOfOneBatchIsEveryBatch, AnUpdateOfSeveralBatchesNamesTheirMeanGradient

An update over one batch prints `every batch`, and one over 4 batches prints
`the mean gradient of 4 batches`.

## TheLearnableScalarsLeaveTheBuffersOut, NoRecordHoldsNoLearnableScalar

A parameter `[8, 6]`, a buffer `[8]` and a parameter `[4]` hold `48 + 4 = 52` learnable
scalars; the buffer's 8 are left out. No record holds none.
