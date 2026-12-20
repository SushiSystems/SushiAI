# tests/core/optim/test_zero_non_finite.cpp


Suite: `Small_ZeroNonFinite`.

Tests `Optim::ZeroNonFinite` and `Optim::make_zero_non_finite`. The fixture is
`TransformTest::TransformRun`: slots on a `HostExecutionBackend`, and `run`, which calls
`before_replay`, records the transform with `Detail::record_and_run` and returns the task count
`record` reported. Every expected value is written by hand and compared exactly.

## ANaNAndAnInfinityBecomeZero

The float32 gradient 1, NaN, -2, +inf, -inf, 0.5 becomes 1, 0, -2, 0, 0, 0.5.

## ADoubleGradientIsZeroedToo

The float64 gradient NaN, 1e300, +inf becomes 0, 1e300, 0: a large finite value stays.

## EverySlotGetsOneTask

Over two slots `record` reports 2 tasks, each gradient is zeroed where it was NaN, and the
parameter of the second slot still holds 8 and 9.

## ItNamesItsTypeAndStatesNoUpdateScale

`type_name` is "zero_nans" and `update_scale` is null.

## NoSlotIsRefused

`make` over no slot fails with `InvalidDescription`, "'zero_nans'" and "at least one parameter".

## TheReaderBuildsItFromAnEntryWithNoKey, TheReaderRefusesAKey

`make_zero_non_finite` over `{}` gives a transform named `K_ZERO_NON_FINITE_TYPE` that zeroes
a NaN; over `{"limit": 1.0}` it fails with `InvalidDescription`, "entry 0" and "'limit'".
