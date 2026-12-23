# tests/core/data/test_random_erasing_transform.cpp

Suites: `Small_RandomErasingTransform`.

Tests `Data::RandomErasingTransform` on [4, 4, 1] images of ones.

## EveryImageLosesOneBoxOfTheStatedArea

With an area of 0.25 and an aspect of 1 each image holds 4 zeros and 12 ones, and keeps its label.

## AProbabilityOfZeroKeepsEveryImage

No pixel changes.

## RefusesAreasAndAspectsNoBoxCanHave

A smallest area above the largest and an aspect above 1 are refused.
