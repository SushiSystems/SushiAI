# tests/core/optim/test_parameter_slot.cpp


Suite: `Small_ParameterSlot`.

Tests `Optim::validate_slots` and the defaults of `Optim::ParameterSlot`. The fixture is
`TransformTest::TransformRun` of `transform_run.hpp`, which allocates on a
`HostExecutionBackend`; each slot holds two elements, and no case reads their values.

## SlotsOfRealFloatsPass, NoSlotPasses

A float32 slot and a float64 slot pass together, and so does an empty list.

## AGradientOfAnotherSizeIsRefused

A parameter of two elements with a gradient of three fails with `InvalidDescription`, the
slot's name, "2 elements" and "gradient has 3".

## AGradientOfAnotherTypeIsRefused

A float32 parameter with a float64 gradient fails with `InvalidDescription` and both type names.

## AnIntegerParameterIsRefused, AHalfParameterIsRefused

An int32 slot fails with "real floating" and a half slot with "half precision".

## ASlotStatesTheFirstAxisAsItsUnitAxis

A slot built from a name and two tensors has `unit_axis` 0, an empty `original_shape` and
`decays` true.
