# tests/vision/imaging/test_partner_mixup_transform.cpp


Suites: `Small_PartnerMixUpTransform` and the parameterised `Small_PartnerMixUpShape`.

Tests `modules/vision/imaging/include/SushiAI/vision/imaging/partner_mixup_transform.hpp`, which
blends a letterboxed partner into a detection sample. This file needs no device. The images are flat,
so one expected byte describes a whole region.

## Helpers

`flat_canvas` returns a 16 by 16 canvas of one level with a box of class 1. `middle_of_three` makes
three uniform draws and returns the middle one, which is the weight at a shape of 2. `blend_of` is
the pixel rule, `round(weight * sample + (1 - weight) * partner)`. `with_shape` returns settings with
a shape, and `ShapeRow` holds one that `make` refuses.

## BothImagesKeepTheirBoxes

A blended sample holds its own box of class 1 and then the partner's box of class 2, each at its own
position.

## TheDefaultWeightIsTheMiddleOfThreeDraws

With `DatasetPartners` over eight images, a copy of the generator makes three partner draws and three
uniform draws. The first partner and the middle uniform draw give the level of every byte, and the
two generators are equal afterwards.

## AShapeOfOneTakesOneDrawAsTheWeight

At a shape of 1 the one uniform draw is the weight.

## APartnerOfAnotherShapeIsLetterboxedWithItsLabels

An 8 by 16 partner on a 16 by 16 canvas covers rows 4 to 11. Rows 3 and 12 blend with the fill value
of 40, rows 4 and 11 with the partner. Its box and its polygon are four pixels lower.

## ASampleWithAMaskIsRefused

`apply` returns `Unsupported` for a canvas with a mask and makes no draw. `check_content`
refuses samples with masks and takes samples with boxes.

## AShapeOutsideItsRangeIsRefused

Suite `Small_PartnerMixUpShape`. `make` refuses the shapes 0, -1 and 257.

## TheDefaultShapeIsTwoAndTheLargestIsTaken

The default settings hold a shape of 2, and `make` takes 256.
