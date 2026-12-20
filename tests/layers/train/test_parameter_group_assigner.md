# tests/layers/train/test_parameter_group_assigner.cpp


Suites: `Small_GroupAssignment`, `Small_SlotGroups`.

Tests `check_group_assignment` and `assign_slot_groups` of `parameter_group_assigner.hpp`. The
slots are default `Optim::ParameterSlot`s with no tensor, since the function writes only their
`group_id`; this file needs no device. The assigners that sort by a rule have a file each.

## FixedAssigner, RefusingAssigner, assignment_of, ids_of

`FixedAssigner` returns the assignment it was built with and `RefusingAssigner` refuses every list
of bindings; both implement `ParameterGroupAssigner`. `assignment_of` builds an assignment of a
count of default groups over a list of indices, and `ids_of` reads the `group_id` of each slot.
Every case sorts the two bindings `weight` and `bias`.

## AnAssignmentThatCoversItsParametersIsAccepted

Two groups over the indices 1, 0, 1 are accepted for three parameters.

## AnAssignmentWithoutAGroupIsRefused

An assignment of no group returns `InvalidDescription` with "holds no group".

## AnAssignmentOfAnotherCountIsRefusedWithBothCounts

Two indices for three parameters return `InvalidDescription` naming "2 parameter(s)" and "has 3".

## AnIndexPastTheGroupsIsRefused

The indices 0, 2 over two groups return `InvalidDescription` naming "parameter 1", "group 2" and
"2 group(s)".

## EachSlotTakesTheGroupOfItsBinding

An assignment of the indices 2, 1 leaves the two slots with the `group_id`s 2 and 1.

## TheGroupsOfTheAssignmentComeBack

The call returns the two groups of the assignment, the second with its `lr_scale` of 0.25.

## AnotherCountOfSlotsIsRefused

Three slots for two bindings return `InvalidDescription` naming "3 slot(s)" and "2 parameter(s)".

## ARefusedAssignmentLeavesTheSlots

An assignment whose second index is 5 over two groups is refused with "group 5", and both slots
keep the `group_id` 0, the first one too.

## TheRefusalOfTheAssignerComesBack

The `InvalidDescription` of a `RefusingAssigner` comes back with its message.
