# tests/vision/imaging/test_dataset_partners.cpp


The dataset source of a mosaic's three partner images.

Suites: `Small_ImagingPartners`, `Medium_ImagingPartners`.

This file needs no device. `Small_ImagingPartners` covers `DatasetPartners` of
`modules/vision/imaging/include/SushiAI/vision/imaging/dataset_partners.hpp`, which draws partners
from the whole dataset.

## DatasetSourceReturnsThreeIndexDrawsInOrder

`choose` on a dataset of 1000 returns three values equal to three `index(1000)` draws of a copy
of the generator, in draw order, and the two generators are equal afterwards.

## DatasetSourceCoversTheDatasetAndNeverLeavesIt

Over 64 samples drawn from one generator seeded 20261007 and a dataset of 7, every partner is
below 7 and every index is a partner at least once.

## DatasetSourceKeepsNoStateBetweenSamples

A source that already answered two calls and a new source return the same partners for the
same index and seed.

## DatasetSourceRejectsSizesOutsideItsRange

A dataset size of 0 and one above the largest `uint32` fail with `InvalidDescription`.

## DatasetSourceAcceptsTheLargestSize

The largest `uint32` is accepted as a dataset size.

## DatasetSourceStopsOnASampleIndexOutOfRange

`choose(4)` on a dataset of 4 stops the process with "index 4". The test is in `Medium_ImagingPartners`
because a death test starts a child process.
