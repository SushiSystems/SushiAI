# tests/layers/train/test_parameter_group_registry.cpp


Suites: `Small_ParameterGroupsSection`, `Small_ParameterGroupsRegistry`,
`Small_ParameterGroupsRefusal`.

Tests `read_parameter_groups` and `K_GROUP_ASSIGNER_REGISTRY` of `parameter_group_registry.hpp`:
which assigner each kind of `parameter_groups` value gives. The model of the file has
`layers.0.weight`, `layers.1.weight`, `layers.1.bias` and `head.weight`. The rule of each assigner
is tested in its own file. This file needs no device.

## assign_model, rows_of_type, RefusedRow

`assign_model` reads a value and sorts the model with the assigner it gives. `rows_of_type` counts
the rows of the registry that state a type. A `RefusedRow` holds a value the reader refuses and
the two things its message must name.

## AnAbsentValueSortsByRole

A null value sorts the model into 0, 0, 1, 0, and group 1 does not decay.

## AnArrayIsReadAsPatternRules

`[{"match": "layers.*", "lr_scale": 0.5}]` sorts the model into 1, 1, 1, 0 and gives group 1 the
scale 0.5.

## AnObjectOfTheTypeLlrdIsALayerDecay

`{"type": "llrd", "decay": 0.5}` sorts the model into 1, 2, 2, 3 and gives group 1 the scale 0.25.

## AnObjectOfTheTypeMupIsAWidthScaling

`{"type": "mup", "width_mult": 2}` sorts the model into 1, 1, 0, 1 and gives group 1 the scale 0.5.

## AnObjectOfTheTypeRoleSortsByRole

`{"type": "role"}` sorts the model into 0, 0, 1, 0, as a null value does.

## ARowHasAFactoryAndATypeOfItsOwn

Suite `Small_ParameterGroupsRegistry`, one case per row of `K_GROUP_ASSIGNER_REGISTRY`: the row has
a factory, and one row of the registry states its type.

## TheValueIsRefused

Suite `Small_ParameterGroupsRefusal`, seven rows, each `InvalidDescription`: a string, a number, an
object without `type`, a `type` that is no string, the type `depth` (the message lists `'role'`,
`'llrd'` and `'mup'`), a key of another type and an array entry without `match`.
