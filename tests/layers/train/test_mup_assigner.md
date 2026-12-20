# tests/layers/train/test_mup_assigner.cpp


Suites: `Small_MuPAssigner`, `Small_MuPOptions`, `Small_MuPSection`, `Small_MuPSectionRefusal`.

Tests `MuPAssigner`, `check_mup_options` and `make_mup_assigner` of `mup_assigner.hpp`. The model of
the file has an embedding table, the weight `input.weight`, and a hidden layer with a weight, a
bias and a normalisation scale. The width is 4, whose reciprocal float64 holds exactly. This file
needs no device.

## four_times_wider, assign_model, RefusedRow

`four_times_wider` returns options of the width 4 and `assign_model` sorts the model with an
assigner over the options it is given. A `RefusedRow` holds an object the factory refuses and the
two things its message must name.

## TheHiddenGroupTakesTheReciprocalOfTheWidth

The assignment holds two groups: `K_MUP_HIDDEN_GROUP` with the scale 0.25 and `K_MUP_BASE_GROUP`
with the scale 1.

## EveryWeightIsHiddenAndEveryOtherRoleIsNot

Without a `read_in` pattern both weights are in the hidden group, and the embedding, the bias and
the scale are in the base group.

## AReadInWeightStaysAtTheBaseRate

With the pattern `input.*`, `input.weight` is in the base group and `layers.0.weight` stays hidden.

## AWidthOfOneLeavesEveryRate

Default options, whose width is 1, give the hidden group the scale 1.

## AReadInPatternNoNameMatchesIsRefused

The pattern `patch_embed.*` returns `InvalidDescription` naming `read_in` and the pattern.

## AWidthThatIsNotPositiveAndFiniteIsRefused

`check_mup_options` refuses the widths 0, -2, infinity and NaN with `InvalidDescription`.

## AnEmptyReadInPatternIsRefused

`check_mup_options` refuses an empty `read_in` pattern.

## AnObjectIsReadIntoItsOptions

`{"type": "mup", "width_mult": 4, "read_in": ["input.*"]}` gives the hidden group the scale 0.25,
leaves `input.weight` in the base group and puts `layers.0.weight` in the hidden one.

## TheObjectIsRefused

Suite `Small_MuPSectionRefusal`, seven rows, each `InvalidDescription`: a value that is no object,
no `width_mult`, a `width_mult` that is no number, a `width_mult` of 0, a `read_in` that is no
array, an empty `read_in` entry and an unknown key.
