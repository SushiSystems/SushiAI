# tests/layers/train/test_calibration.cpp

Suites: `Small_TrainTemperatureScaling`, `Small_TrainTemperatureScalingFactor`,
`Small_TrainTemperatureScalingSet`, `Small_TrainTemperatureScalingTemperature`,
`Small_TrainCalibrationError`, `Small_TrainCalibrationErrorRefusal`, `Small_TrainBrierScore`.

Tests `fit_temperature`, `mean_negative_log_likelihood`, `expected_calibration_error` and
`brier_score` of `modules/layers/train/include/SushiAI/train/calibration.hpp`. The sets come
from `calibration_test_support.hpp`: groups of four two-class rows with the logits `[f * ln 3, 0]`
and the labels 0, 0, 0, 1, where `f` is the factor of overconfidence. At `f = 1` three of four rows
are right and the logits say 3/4, so the loss is least at `T = 1`: at inverse temperature 1 each
right row adds `-m (1 - p)` to the slope of the loss and the wrong one adds `m p`, with `p = 3/4`,
and the three and the one cancel. Scaling the logits by `f` moves the least point to `T = f`.

## TheFittedTemperatureEqualsTheFactor

One promise over the factors 1, 1.5, 2 and 4: the fitted `ln T` is `ln f` within the derived bound.
The bound is the sum of three terms. The search stops at `K_TEMPERATURE_LOG_TOLERANCE`. The margin is
a float, so it is off by at most the float unit roundoff, relative, which moves the least point of
`ln T` by at most that. The loss is evaluated to `rows + 8` rounded operations in double, an error
`e = (rows + 8) u L` of a loss `L`, so two points whose losses differ by under `2e` cannot be told
apart; with the second derivative of the loss in `ln T` at the minimum, `m^2 p (1 - p)`, that is
`sqrt(4 e / (m^2 p (1 - p)))`. The least loss is `(3 ln(4/3) + ln 4) / 4`.

## TheLossOfAnOverconfidentSetIsTheHandValue

At `f = 2` a row is right with probability 9/10, so the mean loss at `T = 1` is
`(3 ln(10/9) + ln 10) / 4`. The bound is the float roundoff of the margin `2 ln 3`, since the loss
moves by at most the change of the margin, plus `rows + 8` rounded operations of the loss.

## ATemperatureDividesTheLogits

The loss of the `f = 2` set at `T = 2` equals the loss of the `f = 1` set at `T = 1` bit for bit,
since doubling a float is exact.

## TheFittedTemperatureLowersTheLoss

On the `f = 2` set the loss at the fitted temperature is below the loss at `T = 1`.

## TheSameSetGivesTheSameTemperature

Two fits of the `f = 3` set return the same double.

## ASetEveryRowOfWhichIsRightFitsTheLowestTemperature

Two rows of `[5, 0]` labelled 0 have no finite minimum; `ln T` is `ln K_MIN_TEMPERATURE` within the
bracket width `K_TEMPERATURE_LOG_TOLERANCE`.

## ASetEveryRowOfWhichIsWrongFitsTheHighestTemperature

The same rows labelled 1 give `ln K_MAX_TEMPERATURE` within the same width.

## TheFitRefusesASetThatDoesNotFit

One promise over seven rows: `fit_temperature` fails with `InvalidDescription` naming
`fit_temperature` for no row, one class, a logit count that is no rows of the classes, a label past
the classes (row 1) or below 0 (row 0), a NaN logit and an infinite logit.

## TheLossRefusesATemperatureOutOfRange

One promise over the temperatures 0, -1, NaN and infinity: `mean_negative_log_likelihood` fails
with `InvalidDescription`, "finite and positive".

## TheErrorOfTheHandSetIsTheHandValue

Four two-class rows: two with the margin `2 ln 3` labelled 0 and 1, two with `ln 3` labelled 0 and 0.
The first pair has confidence 9/10, which is bin 13 (13.5 of 15), and one of the two is right, so its
gap is `|1 - 1.8| = 0.8`. The second pair has confidence 3/4, bin 11 (11.25), and both are right, so
`|2 - 1.5| = 0.5`. The other bins are empty. The error is `(0.8 + 0.5) / 4 = 0.325`. The bound is the
float roundoff of the widest margin times the largest slope of the logistic function, 1/4, which
bounds how far a confidence moves, plus eight rounded operations of the sums.

## ACalibratedSetHasNoError

Eight rows at 3/4 with six right fill bin 11 with an accuracy equal to its mean confidence; the
error is 0 within the float roundoff of the margin times 1/4.

## AConfidenceOfOneIsInTheLastBin

The logits `[100, 0]` labelled 1 give a confidence of exactly 1, since `exp(-100)` is under half a
unit of 1. The row is wrong and lands in bin 14, so the error is exactly 1.

## ATemperatureDividesTheLogits

The error of the `f = 2` set at `T = 2` equals that of the `f = 1` set at `T = 1` bit for bit.

## ScalingByTheFittedTemperatureLowersTheError

At `f = 2` the confidence is 9/10 and the accuracy 3/4, so the error before scaling is
`0.9 - 0.75 = 0.15` within the bound of the hand case. The error at the fitted temperature is below
it.

## TheMetricRefusesWhatDoesNotFit

One promise over four rows: `expected_calibration_error` fails with `InvalidDescription` naming
`expected_calibration_error` for no row, a label past the classes, a temperature of 0 and a NaN
temperature.

## TheScoreOfTheHandSetIsTheHandValue

On the hand set of the calibration error, the rows at 9/10 add `2 * 0.1^2` and `2 * 0.9^2` and
the two at 3/4 add `2 * 0.25^2` each, so the mean is `(0.02 + 1.62 + 0.25) / 4 = 0.4725`. The
bound is the float roundoff of the widest margin, doubled for the slope of the score, plus the
eight rounded operations of the sums.

## ATemperatureDividesTheLogits (Brier)

The score of the `f = 2` set at `T = 2` equals that of the `f = 1` set at `T = 1` bit for bit.

## ASetThatDoesNotFitIsRefused

A label past the classes is refused as `InvalidDescription`, naming `brier_score` and `label 2`.
