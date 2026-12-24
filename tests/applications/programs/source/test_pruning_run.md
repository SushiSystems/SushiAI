# tests/applications/programs/source/test_pruning_run.cpp

Suites: `Medium_PruningRun`, `Small_PruningRun`.

Tests `sushiai prune`'s logic in `pruning_run.hpp`.

## ReadsTheCommandLine

The files, the share, the stage of the schedule and `--force` reach the request.

## RefusesAnIncompleteCommandLine

A missing file, a missing share or a flag without a value is refused.

## APrunedClassifierRecoversUnderDistillation

A rings classifier with two hidden rows of 32 loses half of each by a Taylor ranking, is trained
with the original as its teacher and classifies within 0.05 of the original's share.

## AQuantisationBlockLeavesTheTaylorRankingAsItIs

The same classifier is pruned with its training file and with that file plus an empty
`quantization` block. Both runs write the same bytes of weights.
