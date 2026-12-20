# tests/layers/train/test_parameter_groups.cpp


Suites: `Small_ParameterGroups`, `Small_ParameterUnitAxis`.

Tests `Train::takes_weight_decay`, which decides by a parameter's role whether weight decay
applies, and `Train::unit_axis_of`, which names the axis a parameter's units lie along.

This file needs no device. Two `static_assert`s at the top of the file pin that both decisions
are constant expressions, which an optimizer and a trainer may rely on when they build slots.

## RoleRow

`RoleRow` holds a parameter role and whether it takes decay.

## TheWeightIsTheOnlyRoleThatDecays

One row per role: the weight takes decay, and the bias, the scale and the embedding table do not.

## UnitAxisRow

`UnitAxisRow` holds a parameter layout, the rank of its layer shape and the expected unit axis.

## OnlyADepthwiseKernelHasItsUnitsAlongItsLastAxis

One row per layout. A plain matrix, a plain vector and a convolution kernel `[out, kh, kw, in]`
have their units along axis 0. A depthwise kernel `[kh, kw, C]` of rank 3 has them along axis
2, its channels; with a rank of 0, a slot that states no layer shape, the answer is 0.
