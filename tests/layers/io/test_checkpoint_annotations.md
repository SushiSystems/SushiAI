# tests/layers/io/test_checkpoint_annotations.cpp

Suites: `Medium_CheckpointAnnotations`.

Tests `IO::read_checkpoint_annotations` and `IO::annotate_checkpoint` of
`checkpoint_annotations.hpp`. Each case writes its input with `IO::CheckpointWriter` into a
scratch folder named after the case: one model record, the run state of an `sgd` with a step count,
and the annotations the case states. The cases touch the file system, so the suite is medium; none
needs a device.

## AnnotationsReadBackFromAFile

A file written with `calibration.temperature` of 1.5 reads that one annotation back.

## AnAnnotatedCopyReplacesTheSameNameAndKeepsTheRest

Annotating a file that holds the temperature and `other` with a new temperature and `added` writes
three annotations in that order, the temperature 2.5. The model record, the run-state owner and the
step count read back as written.

## AFileMayBeAnnotatedOverItself

With the input as the output, a file with no annotation ends with the one temperature.

## AFileThatIsNoCheckpointIsRefusedAndWritesNothing

A text file fails with `InvalidFile`, "not a SushiAI checkpoint", and no output file exists.
