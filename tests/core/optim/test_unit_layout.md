# tests/core/optim/test_unit_layout.cpp


Suites: `Small_UnitLayout`, `Small_UnitLayoutRow`.

Tests `Optim::unit_layout_of` and `Optim::has_fan_axes`. The fixture extends
`TransformTest::TransformRun` with `shaped_slot`, a slot of zeros whose tensors have a stated
shape and whose units lie along a stated axis.

## TheLayoutCountsTheUnitsAlongTheStatedAxis

One row per layer shape and unit axis. The expected numbers follow from row-major order: the
units are the extent of the axis, the inner count is the product of the extents behind it, and
the fan is the element count divided by the units.

| Layer shape | Unit axis | Units | Inner | Fan |
| --- | --- | --- | --- | --- |
| `[5]` | 0 | 1 | 5 | 5 |
| `[2, 3]` | 0 | 2 | 3 | 3 |
| `[2, 3]` | 1 | 3 | 1 | 2 |
| `[2, 3, 4]` | 0 | 2 | 12 | 12 |
| `[2, 3, 4]` | 1 | 3 | 4 | 8 |
| `[2, 3, 4]` | 2 | 4 | 1 | 6 |

A vector is one unit over all of its elements, whatever the axis says.

## OnlyALayerShapeOfTwoOrMoreAxesHasAFan

`has_fan_axes` is false for `[5]` and true for `[2, 3]`.

## AStatedLayerShapeDecidesTheUnitsOfAFlatParameter

A parameter of six elements in one axis whose `original_shape` is `[2, 3]` has a fan, two units
and an inner count of three.

## AnAxisTheShapeDoesNotHaveIsRefused

Unit axis 2 on `[2, 3]` fails with `InvalidDescription`, the slot's name, "unit axis 2" and
"2 axes"; unit axis -1 fails the same way.

## ALayerShapeOfAnotherSizeIsRefused

An `original_shape` of `[2, 4]` over six elements fails with "holds 6 elements" and "layer shape
holds 8".
