# Auditing a dataset

`sushiai audit` reads the data a training file names and reports what is wrong with it before a
run does. It runs on the host, trains nothing and reads no weights.

**Describes:** `applications/programs/source/audit.cpp`,
`applications/programs/source/training_audit.cpp`,
`modules/core/data/source/dataset_audit.cpp`,
`modules/vision/datasets/source/split_audit.cpp`

## Running it

```bash
sa audit train.json
```

The training file is the one `sushiai train` reads. The audit takes its `data` block and, when
it has one, the `data` block of `validation`, with the input size and the normalisation the model
file gives them.

The exit code is 0 for no fault, 2 when the report names at least one and 1 when the audit could
not run, such as for a model file that does not load.

## What it reads

A split whose reader is a vision reader is read twice over: its files first, then its batches.

The file pass opens every image and mask the reader lists. It names a file that is missing or
holds no byte, an image or a mask that does not decode, a box of no width or no height, and a box
that reaches more than 0.01 of the image past an edge. It hashes the bytes of every image.

The batch pass reads each batch once, as the data block produces it: fitted, normalised and put
through the `pipeline` the block names. It names a batch that cannot be read, an input or a
target value that is NaN or infinite, a class index no class has and a class that never occurs or
is at least ten times rarer than the commonest. It prints the count of every class as a list that
an objective's `class_counts` takes and, for
`float32` inputs, the mean and the deviation of each channel. To measure the images as they are
stored, leave `normalise` and `pipeline` out of the block for the audit.

Two files of the same bytes, one in each split, are reported as shared between the splits.

A mixture has the file pass source by source, with the files and faults of all of them counted
together; a source that cannot be listed is reported as unreadable and the others are still read.

Every other dataset type has the batch pass only.

## What it does not see

- A label file the reader refuses, or a split it cannot list, is reported as an unreadable split
  with the reader's own message, and the rest of that split is not read. Fix the file and run
  the audit again.
- The batch pass reads full batches, so the samples past the last one are counted by the file
  pass only.
- The files of the record formats (CIFAR, IDX) are compared between splits as whole files, so
  one record copied from one file into another is not found.
- The COCO reader leaves out an annotation of no width or height before the audit sees it.

## Reading the report

```
sushiai audit
----------------------------------------------------------------
file       : train.json

split      : 'data', 5 files, 4 samples in full batches
  fault      : corrupt image: train/images/train/broken.png: ...
  fault      : degenerate box: train/images/train/flat.jpg: object 0 has no width or no height

between the splits:
  fault      : shared between splits: val/images/val/a.jpg: holds the bytes of '...'

faults     : 3
```

A list prints at most twenty faults of one kind and then how many more there are.
