# tests/layers/train/test_early_stopping.cpp


Suite: `Small_EarlyStopping`.

Tests `Train::EarlyStopping` of `early_stopping.hpp`. The expected counts are worked by hand from
the rule: an observation that beats the best value by more than `min_delta` becomes the best and
clears the stale count, any other adds one to it, and the run stops when the count reaches
`patience`.

## options_of, scalars_of

`options_of` returns options with a patience, a goal and a margin. `scalars_of` views the scalars
of a `Optim::RunState` as the span `restore_run_scalars` takes.

## AFreshCounterHasNoBestAndDoesNotStop

Before any observation `best()` is empty, `stale()` is 0 and `should_stop()` is false.

## ABetterValueIsTheBestAndClearsTheStaleCount

1.0, 1.5 and 0.5 under `Minimise`: the first and the third are reported as improvements, the
second is not, and the count is 0 behind the third with a best of 0.5.

## PatienceObservationsWithoutABestStopTheRun

With a patience of 2, 1.0 then 1.0 leaves the count at 1 and the run going; 2.0 makes it 2 and
`should_stop()` true.

## AValueInsideTheMarginIsStale

With a margin of 0.1 and a best of 1.0, 0.95 is not below 0.9, so it is stale and a patience of 1
stops the run; the best stays 1.0.

## ALargerValueIsBetterUnderMaximise

0.7 then 0.9 under `Maximise`: 0.9 is the improvement and the best.

## AValueThatIsNotFiniteIsStale

A NaN as the only observation is no improvement, leaves `best()` empty and, with a patience of 1,
stops the run.

## TheKeptScalarsRestoreTheCount

A counter with a patience of 3 observes 1.0, 2.0 and 3.0, so its best is 1.0 and its count 2. It
appends three scalars. A second counter restores them, does not stop yet, and stops after one more
stale observation, which shows the count came across.

## ARunStateWithoutItsScalarsIsRefused

Restoring from an empty run state is `Incompatible`; the message names `early_stopping.best` and
the key `'early_stopping'`.

## APatienceBelowOneIsRefused, ANegativeMarginIsRefused

`make` returns `InvalidDescription` naming `'patience'` with 0 and `'min_delta'` with -0.5.
