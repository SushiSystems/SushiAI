# tests/layers/train/test_role_group_assigner.cpp


Suites: `Small_RoleGroupAssigner`, `Small_RoleGroupSection`.

Tests `RoleGroupAssigner` and `make_role_assigner` of `role_group_assigner.hpp`, the assigner a
training file without `parameter_groups` gets. The model of the file has one binding of each role:
a weight, a bias, a normalisation scale and an embedding table. This file needs no device.

## TheWeightIsApartFromEveryOtherRole

The weight is in `K_DECAYED_ROLE_GROUP` and the three other roles are in `K_UNDECAYED_ROLE_GROUP`.

## OnlyTheGroupOfTheWeightsDecays

The assignment holds two groups. `decays` is true for the group of the weights and false for the
other, and both have an `lr_scale` of 1.

## NoParameterStillGivesBothGroups

An empty list of bindings gives two groups and no index.

## AnObjectOfTheTypeBuildsTheAssigner

`make_role_assigner` over `{"type": "role"}` builds an assigner whose assignment has two groups.

## AKeyTheObjectDoesNotHaveIsRefused

`{"type": "role", "decay": 0.5}` returns `InvalidDescription` naming `parameter_groups` and
`'decay'`.
