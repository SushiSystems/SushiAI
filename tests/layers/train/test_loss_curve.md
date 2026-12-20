# tests/layers/train/test_loss_curve.cpp


Suites: `Small_LossSmoother`, `Small_LossCurve`, `Medium_LossCurveFatal`.

Tests `Train::LossSmoother`, `lowest_point`, `steepest_point` and `suggest_rate` of
`loss_curve.hpp`. `points_of` builds points whose loss and smoothed loss are the same value, so a
case states only the curve the functions read.

## TheFirstLossIsItsOwnAverage, ALaterLossIsAveragedWithTheWeightsOfTheDecay

The smoother keeps `a = d * a + (1 - d) * loss` and returns `a / (1 - d^n)` after `n` losses. With
`d = 0.5` and the losses 4, 2 and 8 the averages are 2, 2 and 5 and the divisors 0.5, 0.75 and
0.875, so the values returned are 4, `2 / 0.75` and `5 / 0.875`.

## ADecayOfZeroReturnsEveryLoss

With `d = 0` the loss 7 comes back unchanged behind the loss 4.

## TheLowestPointIsTheFirstOfEquals

Of the smoothed losses 5, 3, 3 and 6 the lowest point is index 1.

## TheSteepestPointStartsTheLargestFallOverEvenRates

The rates 1, 10, 100 and 1000 are one `ln 10` apart, so the falls of 1, 4 and 1 between the
smoothed losses 10, 9, 5 and 4 compare as they stand. The steepest starts at index 1.

## AFallIsMeasuredPerLogarithmOfTheRate

Between the rates 1, 2 and 16 the smoothed loss falls by 2 over `ln 2` and by 5 over `3 ln 2`.
The slopes are `-2 / ln 2` and `-(5 / 3) / ln 2`, so the steepest fall starts at index 0 although
the second fall is larger.

## AFallBehindTheLowestPointIsPassedOver

The smoothed losses 10, 9, 1, 50 and 2 are lowest at index 2. The fall from 50 to 2 behind it is
the largest of the curve and is not read: the steepest point is index 1.

## ALossThatOnlyRisesHasNoSteepestPoint

The smoothed losses 1, 2 and 3 are lowest at their first point, so no step is read and nothing is
returned. A span without points returns nothing either.

## TheSuggestionIsTheSteepestRateBelowATenthOfTheLowest

Rates 1 to 1000 with the smoothed losses 10, 9, 5 and 4: the steepest rate is 10, the lowest
rate 1000, and the suggestion is `min(10, 100) = 10`.

## TheSuggestionIsATenthOfTheLowestRateBelowTheSteepest

Rates 1, 2 and 4 with the smoothed losses 10, 9.9 and 2: the steepest rate is 2, the lowest rate
4, and the suggestion is `min(2, 0.4) = 0.4`.

## FewerThanThreePointsSuggestNoRate, ALossThatNeverFallsSuggestsNoRate

Two points are `InvalidDescription` and the message counts them. Three points that only rise are
`InvalidDescription` too; the message says the loss never fell and names the first rate, 0.5, as
the one to go below.

## TheLowestPointOfNoPointIsFatal

`lowest_point` of an empty span stops the process.
