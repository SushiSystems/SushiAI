# tests/vision/imaging/test_full_affine_transform.cpp


Suites: `Small_FullAffineTransform` and the parameterised `Small_FullAffineRefusal`.

Tests `modules/vision/imaging/include/SushiAI/vision/imaging/full_affine_transform.hpp`, the warp by
`M = T S R H P C`. This file needs no device. The expected position of a point comes from the six
steps applied to it one after another in double, with the draws replayed on a copy of the generator,
so no matrix of the unit takes part in it.

## Tolerance and helpers

`K_PIXEL_TOLERANCE` is 32768 float unit roundoffs, about 2e-3 pixels: a mapped point sums eighteen
products of up to 512, and the tolerance is 64 such errors.

`replay_draws` makes the seven draws `s`, `tx`, `ty`, `a`, `b`, `px`, `py`, and `map_step_by_step`
centres, projects, shears, turns, scales and moves one point. `every_factor` returns settings that use
all seven, `perspective_only` settings that use the last two at their largest range, and `with_ranges`
settings with four given half-ranges. `flat_canvas` returns a one-channel canvas at level 200.
`bounds_of`, `expect_box_near` and `expect_point_near` compare boxes and vertices. `RefusalRow` holds
settings of which one is out of range.

`K_BEHIND_SEED` is a seed whose two perspective draws are both positive and large enough to put a
corner of a 512 by 512 image, `K_WIDE_SIDE`, behind the view. Each case that uses it asserts so.

## ZeroRangesKeepTheSample

With every range at zero, the bytes and the box stay.

## AWarpMakesSevenDraws

A copy of the generator that makes the seven draws equals the one `apply` used, with every range in
use and with every range at zero.

## ABoxBecomesTheBoundsOfItsFourMappedCorners

A box without a polygon keeps its class and becomes the bounds of its four mapped corners.

## APolygonMapsEveryVertexAndGivesTheBox

A triangle inside the output keeps its three vertices, each mapped step by step, and its bounds are
the box.

## PixelsMoveWithTheLabels

A white square on black, with a box on the outermost pixels of the square, is warped. Every pixel
above level 200 lies in the warped box widened by half a pixel, and more than 20 pixels are that
bright.

## TheAreaOutsideIsTheBorderInTheImageAndVoidInTheMask

A 16 by 16 sample in a 64 by 64 output leaves the first pixel at 114 in the image and at the void value
in the mask. The middle pixel holds the sample's level and its mask value.

## APixelBehindTheViewTakesTheBorder

The last output pixel has a negative depth on the way back to the source. It holds the border value
and the void value, although a division by that depth would land inside the source.

## AnObjectWithAPointBehindTheViewIsDropped

Of a box over the whole image, a triangle with one vertex at the first corner and a small box at the
centre, only the last one stays.

## ASettingOutsideItsRangeIsRefused

Suite `Small_FullAffineRefusal`. `validate_full_affine` and `make` return `InvalidDescription` and name
the setting for a scale of 1, degrees of 181 and -1, a shear of 81 and a perspective of 0.02.

## MakeTakesTheLargestSettingsAndRefusesAnEmptyOutput

The largest degrees, shear and perspective pass the check. An output of 0 by 16 is refused.
