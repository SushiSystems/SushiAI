# tests/layers/train/test_lr_finder.cpp


Suites: `Small_SweepRates`, `Small_SweepRatesBrokenLoss`, `Small_LRFinderOptions`,
`Small_LRFinder`, `Medium_LRFinderFatal`.

Tests `Train::sweep_rates` and `Train::LRFinder` of `lr_finder.hpp`. The sweep is tested through
`ScriptedStep` of `sweep_fakes.hpp`, which returns the losses a case scripts and records the rate
of every call, so no case needs a model. The finder is tested on the host backend through
`DescendingStep`, a step that moves everything a training step moves.

## plain_sweep

Five steps from `2^-8` to 1 with a smoothing of 0, so the smoothed loss of a point is its loss,
and a stop factor of 4. The rates worked by hand are `2^-8`, `2^-6`, `2^-4`, `2^-2` and 1, as in
`test_rate_sweep.md`.

## EveryStepRunsAtTheRateOfItsPlace

Five losses of 1 give five calls at the five rates, the ends exactly, and five points whose
rates are the rates the step was given. The sweep did not end early.

## APointHoldsTheLossAndItsSmoothedValue

With a smoothing of 0.5 and the losses 4, 2 and 8 the points hold those losses and the smoothed
values 4, `2 / 0.75` and `5 / 0.875`, the ones `test_loss_curve.md` works out.

## ALossAboveTheStopFactorEndsTheSweepBehindItsPoint, ALossAtTheStopFactorGoesOn

The losses 2, 1, 3 and 4.5 have a lowest of 1. 3 is not above `4 * 1`; 4.5 is, so the sweep ends
behind the fourth point, reports that it ended early, and the fifth step never runs. A loss of
exactly 4 behind a lowest of 1 does not end it.

## ALowestLossOfZeroOrBelowNeverEndsTheSweep

The losses -1, 5, 100, 0 and 50 have a lowest of -1, which a factor says nothing about: all five
steps run.

## ALossThatIsNotFiniteEndsTheSweepWithoutAPoint

Two rows, a NaN and an infinity as the second loss. The curve holds the first point only, reports
that it ended early, and two steps ran.

## AFailedStepEndsTheSweepWithItsFailure

A step that fails at its third call ends the sweep with that `DeviceFailed` status after three
calls.

## OptionsOutsideTheirRangeAreRefusedBeforeAnyStep

One step is `InvalidDescription` naming `'steps'`, and the step was never called.

## MakeRefusesOptionsOutsideTheirRange, AFinderKeepsItsOptions

`LRFinder::make` refuses a first rate of -1 by name, and a finder made from `plain_sweep` returns
its 5 steps and its first rate.

## FinderCase, DescendingStep

`FinderCase` holds an `Optim::SGD` with a rate of `K_OWN_RATE` (`2^-5`) and a momentum of 0.5
over the slot of `make_pair_slot`, a `ScalarKeeper` counting 3, and the parameter as the state a
finder restores. `DescendingStep::run` sets the rate, writes the gradient (1, -1), steps the
optimizer, adds one to the keeper's count and returns a loss of 2.

## TheFinderReturnsTheCurveOfItsStep

Over a scripted step the finder returns the five scripted losses at the rates the step saw.

## TheStepOfTheCaseMovesWhatTheFinderRestores

One call of `DescendingStep` at a rate of 0.25 leaves the parameter at
`1 - 0.25 * (1, -1) = (0.75, 1.25)`, the momentum at (1, -1), the step count at 1 and the keeper
at 4. The case shows that the next one restores something.

## TheStateIsAsItWasBehindTheSweep

Behind five such steps under the finder the parameter holds (1, 1), the momentum buffer the
values read before the sweep, the step count 0, the rate `K_OWN_RATE` and the keeper 3.

## AFailedStepStillRestoresTheState

A step that fails behind its second update fails the finder with its `DeviceFailed` status, and
the parameter, the momentum, the step count, the rate and the keeper are restored all the same.

## ANullKeeperIsFatal

A null pointer among the keepers stops the process.
