# tests/layers/train/test_checkpoint_policy.cpp


Suite: `Small_CheckpointPolicy`.

Tests `Train::CheckpointPolicy` of `checkpoint_policy.hpp` against a store that records file names
and writes nothing. The expected lists are worked by hand from the rule in the header: an
observation first settles the best value and the epoch files among the best `keep_top_k`, then
writes the epoch file, removes the one it displaced, writes `best.sushi` at a best value and
`last.sushi` when asked.

## RecordingStore, quiet_options, kept_epochs, scalars_of

`RecordingStore` implements `Train::CheckpointStore`: it appends the file name of each save and
each removal to two lists, and returns `InvalidFile` from `save` when `fail_saves` is set.
`quiet_options` returns options for the folder `run` with every file turned off, so a case turns
on the one it tests. `kept_epochs` lists the epochs of `kept()`. `scalars_of` views the scalars of
a run state.

## TheLastFileFollowsEveryObservation

With `save_last` alone, two observations save `last.sushi` twice, whatever the values.

## TheBestFileFollowsABestValueOnly

With `save_best` alone and the values 0.9, 1.4, 0.3 under `Minimise`, `best.sushi` is saved at the
first and the third; `best()` is 0.3.

## TheBestEpochFilesAreKeptAndTheOthersRemoved

`keep_top_k` is 2 and the values are 0.9, 0.5, 0.7, 0.8. Epochs 1 and 2 fill the two places.
Epoch 3 (0.7) beats epoch 1 (0.9), so its file is saved and `epoch_1.sushi` removed. Epoch 4 (0.8)
beats neither 0.5 nor 0.7 and writes nothing. The kept epochs are 2 then 3, best first.

## TheLargerValuesAreKeptUnderMaximise

`keep_top_k` is 1 under `Maximise`: 0.8 displaces 0.6, so `epoch_1.sushi` is removed and epoch 2
is kept.

## AnEqualValueStaysBehindTheEarlierEpoch

Three epochs with the value 0.5 and two places: epochs 1 and 2 are kept in that order, and epoch 3
neither enters nor removes a file, because an equal value does not improve on a kept one.

## AValueThatIsNotFiniteIsNeitherBestNorKept

A NaN with every file turned on saves `last.sushi` only; `best()` is empty and no epoch file is
kept.

## AFailureOfTheStoreIsReturned

A store that fails its saves makes `observe` return that `InvalidFile` with the store's message.

## TheKeptScalarsRestoreTheBestAndTheFiles

A policy with two places observes 0.9 and 0.5 and appends its scalars. A second policy over a
fresh store restores them and observes 0.7 at epoch 3: it saves `epoch_3.sushi` only, removes
`epoch_1.sushi`, keeps epochs 2 and 3 and reports a best of 0.5. The removal of a file the second
store never saved shows the kept list came across, and the missing `best.sushi` shows the best
value did.

## ARunStateWithoutItsScalarsIsRefused

Restoring from an empty run state is `Incompatible`; the message names `checkpoint_policy.best`
and the key `'checkpoint_policy'`.

## TheEpochPathIsUnderTheDirectory

`epoch_path(12)` is `run/epoch_12.sushi`.

## OptionsThatWriteNoFileAreRefused, AnEmptyDirectoryIsRefused, ANegativeCountOfKeptFilesIsRefused

`make` returns `InvalidDescription`: for options with `save_last` and `save_best` false and
`keep_top_k` 0, naming the key and the three settings; for an empty `directory`; and for a
`keep_top_k` of -1, naming it with the value.
