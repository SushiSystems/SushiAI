# tests/core/optim/test_gradient_accumulator.cpp


Suites: `Medium_GradientAccumulator`, `Small_GradientAccumulator`, `Medium_GradientAccumulatorFatal`.

Tests `Optim::GradientAccumulator` of `gradient_accumulator.hpp`. The medium cases run the two
device kernels of `accumulation_kernels.cpp` on the engine of the program; the oracle of each is
the mean or sum worked out by hand, over values a float32 holds exactly, so the comparisons are exact.

## make_slots, make_accumulator, AccumulatorSteps, compile

`make_slots` returns one float32 slot per list of gradient values. `make_accumulator` builds an
accumulator over slots with a `GradientReduction`, `Mean` unless a case names `Sum`. `AccumulatorSteps` holds an accumulator with `summing()` and
`releasing()` each compiled into a step of its own over a graph with no node, as
`Train::MicroBatchStep` places them in two plans; `compile` builds it.

## TwoReplaysReleaseTheirMean

The gradient holds 2, 4, 6 at the first replay of the sums and 4, 0, -6 at the second. The
release writes 3, 2, 0 over it.

## ASumReductionReleasesTheGradientsAddedUp

The replays of `TwoReplaysReleaseTheirMean` on a `Sum` accumulator release 6, 4, 0, their
elementwise sum.

## OneReplayReleasesItsOwnGradient

One replay sums 2, -4, 6, the gradient is overwritten with zeros, and the release writes 2, -4, 6
back: the factor of one replay is 1.

## AReleaseStartsTheNextSumAtZero

After a sum and a release of 2, 4, 6, a sum and a release of 10, 20, 30 write 10, 20, 30. A sum
the release had left standing would give 12, 24, 36.

## EverySlotHasASumOfItsOwn

Two slots of two and three elements are summed twice and released: 1, 1 and 3, 5 give 2, 3, and
8, 8, 8 and 0, 0, -8 give 4, 4, 0.

## PendingCountsTheReplaysSinceTheLastRelease

`pending()` is 0 on a new accumulator, 2 after two replays of the sums and 0 after the release.

## EachRecorderRecordsOneTaskPerGradient

Over three slots `gradient_count()` is 3, and each of the two steps holds three operations.

## NoSlotIsRefused

`make` over an empty span returns `InvalidDescription` with "at least one parameter".

## AReleaseWithNothingSummedIsFatal

`before_replay()` of `releasing()` on a new accumulator stops the process with "none has run":
a mean over no replay has no value.
