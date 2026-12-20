# tests/applications/programs/source/test_checkpoint_mean.cpp


Suites: `Small_CheckpointMeanRequest`, `Medium_CheckpointMean`.

Tests `Apps::read_checkpoint_mean_request` and `Apps::write_checkpoint_mean` of
`applications/programs/source/checkpoint_mean.hpp`, the two functions `sushiai average` is made
of. `tests/layers/io/test_checkpoint_average.cpp` covers the mean itself; the medium cases here
cover the folder and the existing-file rule around it.

## read, write_file, read_value

`read` passes a list of words to the reader. `write_file` writes a checkpoint of one float32
record `w` of one element, and `read_value` reads that element back.

## Medium_CheckpointMean

The fixture creates a scratch folder, named after the case, holding `a.sushi`, whose `w` is 1,
and `b.sushi`, whose `w` is 3. `request_for` returns a request over the two that writes a given output.

## TheWordsThatAreNoFlagAreTheCheckpoints

`a.sushi --output mean.sushi b.sushi` reads as the checkpoints `a.sushi` and `b.sushi` in that
order, the output `mean.sushi` and `ExistingFiles::Refuse`.

## TheShortOutputFlagAndTheForceFlagAreRead

`--force a.sushi -o mean.sushi` reads the output `mean.sushi` and `ExistingFiles::Replace`.

## NoCheckpointIsRefused, NoOutputIsRefused

A line of the output alone returns `InvalidDescription` with "no checkpoint was given", and a line
of two checkpoints alone returns it with "no output file was given". Both quote
"usage: sushiai average".

## AnOutputFlagWithoutAFileIsRefused, ASecondOutputFlagIsRefused

`--output` as the last word returns `InvalidDescription` with "'--output' names no file", and a
second output flag returns it with "'--output' is given twice".

## TheMeanIsWrittenIntoAFolderItCreates

An output two folders deep under the scratch folder, neither of which exists, is written. Its `w`
is 2, the mean of 1 and 3, and the report counts 2 files.

## AnOutputThatExistsIsRefusedAndLeftAsItWas

With an output that already holds 9, the call returns `Incompatible` naming `mean.sushi` and
"exists already", and the file still holds 9.

## ARequestToldToReplaceWritesOverTheOutput

The same output under `ExistingFiles::Replace` holds 2 after the call, and the report counts 1
averaged record.
