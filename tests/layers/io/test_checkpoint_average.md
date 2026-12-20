# tests/layers/io/test_checkpoint_average.cpp


Suites: `Medium_CheckpointAverage`.

Tests `IO::average_checkpoints` of `checkpoint_average.hpp`. Every case writes its input files
with `IO::CheckpointWriter` into a scratch folder named after the case, takes their mean into `mean.sushi` of that
folder, and reads the mean back with `IO::CheckpointReader`. The cases touch the file system, so
the suite is medium; none needs a device. Each expected element is the arithmetic mean of the
values the case writes, worked by hand.

## WrittenRecord, record_of, floats, write_file, write_file_with_run_state

`WrittenRecord` is a `TensorRecord` and its payload bytes. `record_of<Element>` builds a
one-axis record of a name, a type and values, and `floats` is its float32 form. `write_file`
writes records as a model state with no run state. `write_file_with_run_state` writes one model
record and a run state of the owner `sgd` with the count `step_count`.

## ReadFile, read_file, elements_of

`read_file` returns the model-state records of a file and the run-state count its header
declares. `elements_of<Element>` returns the payload of a record as values.

## Medium_CheckpointAverage

The fixture owns a `ScratchDirectory` and creates it in `SetUp`. `write` puts a file into it,
`average` takes the mean of a list of paths into `output()`.

## AFloat32RecordHoldsTheMeanOfEachElement

{1, 2, 3} and {3, 6, -3} give {2, 4, 0}. The report counts 2 files, 1 averaged record and no
copied one.

## AFloat64RecordIsAveragedInFloat64

1 and 1 + 2^-30 give 1 + 2^-31, which float64 holds and float32 rounds to 1: the sum is not
taken in float32.

## AnIntegerRecordIsTakenFromTheFirstFile

An int64 record of 7 in the first file and 9 in the second is 7 in the mean. The report counts no
averaged record and 1 copied one.

## RecordsAreMatchedByNameNotByPosition

The first file lists `w` then `b` and the second `b` then `w`. The mean lists `w` then `b`, the
order of the first file, with `w` at 3, the mean of 1 and 5, and `b` at 20, the mean of 10 and 30.

## TheMeanOfThreeFilesDividesByThree

3, 6 and -3 give 2, and the report counts 3 files.

## TheMeanHoldsNoRunState

Two files that each hold a run state give a mean whose header declares no run-state record, and
whose `w` is 1.5, the mean of 1 and 2.

## NoFileIsRefused

An empty list returns `InvalidDescription` with "at least one checkpoint".

## AMissingFileIsRefusedAndNoMeanIsWritten

A list whose second path does not exist returns `FileNotFound` naming `absent.sushi`, and
`mean.sushi` does not exist afterwards.

## AnotherCountOfRecordsIsRefused

A second file of two records against a first of one returns `Incompatible` naming `b.sushi`,
"holds 2 model-state records" and `a.sushi`.

## ARecordTheFirstFileLacksIsRefused

A second file whose one record is `v`, against a first whose record is `w`, returns
`Incompatible` with `'v'` and "does not hold".

## ARecordOfAnotherElementTypeIsRefused

`w` as float64 in the second file against float32 in the first returns `Incompatible` with
"'w' as float64" and "as float32".

## ARecordOfOtherExtentsIsRefused

`w` of one element against `w` of two returns `Incompatible` with "'w' with shape" and `a.sushi`.

## AHalfRecordIsRefused

A file whose record is of the type half returns `Unsupported` with "'w' as half".
