# tests/core/optim/test_parameter_group.cpp


Suites: `Small_ParameterGroup`, `Small_ParameterGroupRefusal`.

Tests `ParameterGroup`, `check_parameter_group` and `resolve_parameter_groups` of
`parameter_group.hpp`. This file needs no device. What a group does to an update is tested in
`test_optimizer.cpp`.

## RefusedRow, scaled, decayed, starting_at, ramping_from, decay_scaled

A `RefusedRow` holds a group the check refuses and the field its message must name. `scaled` and
`decayed` return a group that changes nothing but its `lr_scale` or its `weight_decay`;
`starting_at`, `ramping_from` and `decay_scaled` do the same for `warmup_initial_lr`,
`warmup_momentum` and `decay_scale`.

## ADeclaredGroupChangesNothing

A default `ParameterGroup` has an `lr_scale` of 1, no decay override and `decays` true.

## AScaleAndADecayOfZeroAreAccepted

`check_parameter_group` accepts an `lr_scale` of 0, which freezes the group, and a `weight_decay`
of 0.

## TheGroupIsRefused

Suite `Small_ParameterGroupRefusal`, eight rows, each checked as group 3. A negative, an infinite
and a NaN `lr_scale` return `InvalidDescription` naming "Parameter group 3" and `lr_scale`; a
negative and a NaN `weight_decay` return it naming `weight_decay`. A negative
`warmup_initial_lr`, a `warmup_momentum` of 1 and a negative `decay_scale` return it naming
theirs.

## AnEmptyListResolvesToOneGroupThatChangesNothing

`resolve_parameter_groups({})` returns one group with an `lr_scale` of 1, no decay override and
`decays` true.

## AListResolvesToItselfInOrder

A list of two groups with the scales 0.5 and 0.25 resolves to those two, in that order.

## AWarmupRisesLinearlyFromItsFirstUpdateToOne

A warmup from update 10 over 4 updates gives the factor 0 before it, a quarter at its first
update, a half at its second and 1 from its fourth on. The expected values are the line between
those ends, worked by hand.

## AListWithARefusedGroupNamesItsIndex

A list whose second group has an `lr_scale` of -1 returns `InvalidDescription` naming "Parameter
group 1" and `lr_scale`.
