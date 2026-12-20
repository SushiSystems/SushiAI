# tests/layers/train/test_lifecycle_sections.cpp


Suite: `Small_LifecycleSections`.

Tests the four readers of `lifecycle_sections.hpp` over JSON parsed in the test. The defaults
checked are the ones the option structs declare.

## parsed, K_BASE

`parsed` returns the tree of a JSON text. `K_BASE` is the folder `runs`, which a relative path of
a section resolves against.

## ANullValueReadsAsNoSection

A null value gives an empty optional from the three object readers and an empty list from the
sink reader, so a training file without a key builds nothing for it.

## AnEmptyEarlyStoppingWatchesTheTrainingLoss

`{}` in a file without validation watches `loss` in the training split under `Minimise`, with a
patience of 10 and a margin of 0.

## TheValidationSplitIsTheDefaultOfAFileThatHasOne

With validation in the file and no `split`, the watched split is the validation one.

## EveryKeyOfAnEarlyStoppingIsRead

`metric`, `split`, `mode`, `patience` and `min_delta` each land in their field; the stated `train`
split overrides the default of a file with validation.

## AMetricOtherThanTheLossNeedsAMode

`{"metric": "accuracy"}` is `InvalidDescription` naming the section, the metric and `'mode'`: only
the loss has a known direction.

## ASplitThatIsNoSplitIsRefused, AModeThatIsNoDirectionIsRefused

`"split": "test"` and `"mode": "lower"` are `InvalidDescription`, each naming the text and the two
spellings the key accepts.

## AnUnknownKeyOfAnEarlyStoppingIsRefused, AnEarlyStoppingThatIsNoObjectIsRefused

The misspelt key `patiense` and the value `5` are `InvalidDescription` naming the section.

## ACheckpointPolicyResolvesItsDirectory

`{"directory": "checkpoints"}` gives `runs/checkpoints`, the training loss, both named files on
and no epoch file.

## EveryKeyOfACheckpointPolicyIsRead

`metric`, `split`, `mode`, `save_last`, `save_best` and `keep_top_k` each land in their field.

## ACheckpointPolicyWithoutADirectoryIsRefused, ASaveLastThatIsNoBooleanIsRefused

`{}` is `InvalidDescription` naming the section and `directory`. `"save_last": 1` is
`InvalidDescription` naming the key.

## AnEmptySpikeGuardHoldsTheDefaults, EveryKeyOfASpikeGuardIsRead

`{}` gives a threshold of 8 deviations, a decay of 0.99, a warm-up of 100 losses and a limit of 5
spikes in a row. A section that states all four keys gives its own values.

## AnUnknownKeyOfASpikeGuardIsRefused

`"action": "skip"` is `InvalidDescription` naming the section and the key: the guard has no action
to choose.

## TheMetricSinksAreReadInOrder

Two entries give two sections in file order, with the paths `runs/metrics.jsonl` and
`runs/tables/metrics.csv`.

## MetricSinksThatIsNoArrayIsRefused, ASinkEntryWithoutAPathIsRefused

An object in place of the array, and an entry with a type only, are `InvalidDescription`; the
second names the entry's index and `path`.

## TwoSinkEntriesThatWriteOneFileAreRefused

Two entries with the path `metrics.txt` are `InvalidDescription` naming entry 1 and the file, since
two sinks appending to one file would interleave their lines.
