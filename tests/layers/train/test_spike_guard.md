# tests/layers/train/test_spike_guard.cpp


Suite: `Small_SpikeGuard`.

Tests `Train::SpikeGuard` of `spike_guard.hpp`. The cases use a decay of 0.5 and a threshold of 2
deviations so the moments can be worked by hand from the update the header states: with the
difference `d` of a healthy loss from the mean, the mean moves by `(1 - decay) * d` and the
variance becomes `decay * (variance + d * (1 - decay) * d)`.

## hand_options, warmed_guard

`hand_options` returns a decay of 0.5, a threshold of 2, a warm-up of 2 losses and a limit of 2
spikes in a row. `warmed_guard` returns a guard that has taken the losses 1 and 3. The first sets
the mean to 1. The second has `d = 2`: the mean moves by 1 to 2, the variance becomes
`0.5 * (0 + 2 * 1) = 1`, so the deviation is 1 and the limit is `2 + 2 * 1 = 4`.

## TheMomentsFollowTheHealthyLosses

The warmed guard reports a mean of 2 and a deviation of 1.

## ALossAboveTheLimitIsASpike, ALossAtTheLimitIsHealthy, ALossBelowTheMeanIsHealthy

4.5 is above the limit of 4 and is a spike that counts 1 in a row. 4.0 is not above it and is
healthy. -100 is healthy: the guard has no lower limit.

## ASpikeDoesNotEnterTheMoments

After a spike of 1000 the mean is still 2 and the deviation still 1.

## ALargeLossInTheWarmupIsHealthy, TheFirstLossIsHealthyWithNoWarmup

With a warm-up of 2, the second loss of 1000 is healthy because nothing is judged yet. With a
warm-up of 0 the first loss of 1000 is healthy too, since no mean exists to judge it against, and
it becomes the mean.

## ALossThatIsNotFiniteIsASpikeInTheWarmup

A NaN as the first loss is a spike that counts 1 in a row.

## AHealthyLossClearsTheCountOfSpikes

A NaN then a loss of 2 leaves the count at 0 and the run going.

## TheRunStopsAtTheLimitOfSpikesInARow

With a limit of 2, `should_stop()` is false after one NaN and true after the second.

## AThresholdOfZeroIsRefused, ADecayOfOneIsRefused, ANegativeWarmupIsRefused, ALimitOfNoSpikeIsRefused

`make` returns `InvalidDescription` naming `'sigma_threshold'`, `'decay'` with its range `(0, 1)`,
`'warmup_steps'` with -1 and `'max_consecutive'` with 0.
