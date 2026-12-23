# tests/layers/train/test_update_cycle.cpp


Suites: `Small_UpdateCycle`, `Medium_UpdateCycleFatal`.

Tests `Train::UpdateCycle` and `Train::check_batches_per_update` of `update_cycle.hpp`. The
expected indices are counted by hand from the rule: an update closes behind the batch that fills
the count and behind the last batch of an epoch.

## closing_batches

Runs an epoch of a number of batches through a cycle and returns the index of each batch for which
`closes_update` returned true. The last batch is passed as the end of the epoch.

## OneBatchPerUpdateClosesBehindEveryBatch

A cycle of 1 over three batches closes at 0, 1 and 2.

## AnUpdateClosesBehindTheBatchThatFillsTheCount

A cycle of 2 over four batches closes at 1 and 3.

## TheLastBatchOfAnEpochClosesWhatIsLeftOver

A cycle of 4 over six batches closes at 3 and at 5, where two batches are left over.

## TheCountStartsAgainBehindAShortUpdate

A second epoch of six batches through the same cycle closes at 3 and 5 again: the two batches
left over do not count towards the first update of the next epoch.

## AnUpdateOpensAtTheBatchBehindAClose

On a cycle of 2, `opens_update()` is true before the first batch, false before the second, and
true again behind the batch that closed the update.

## ThePendingCountFollowsTheOpenUpdate

Two batches into a cycle of 3, `pending()` is 2 and `batches_per_update()` is 3.

## NoBatchPerUpdateIsRefused, APositiveCountPassesTheCheck

`check_batches_per_update(0)` returns `InvalidDescription` with "at least one batch", and a count
of 1 passes.

## ACycleOfNoBatchIsFatal

Constructing `UpdateCycle(0)` stops the process with "at least one batch".
