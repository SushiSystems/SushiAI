# tests/core/optim/test_clip_by_value.cpp


Suites: `Small_ClipByValue`, `Small_ClipByValueLimit`, `Small_ClipByValueCheck`.

Tests `Optim::ClipByValue`, `Optim::check_clip_bound` and `Optim::make_clip_by_value` on the
fixture of `transform_run.hpp`. Every value is a small multiple of a power of two, so the
comparisons are exact.

## AnElementOutsideTheLimitIsSetToIt

With a limit of 1.5 the gradient -4, -1.5, 0.25, 1.5, 3 becomes -1.5, -1.5, 0.25, 1.5, 1.5, and
`record` reports one task.

## TheLimitBoundsTheUnscaledGradient

Run with an inverse loss scale of 0.5, the gradient -8, -3, 0.5, 3, 6 holds a scale of 2, so
the limit of 1.5 bounds it at 3: the result is -3, -3, 0.5, 3, 3.

## ItKeepsItsLimitAndStatesNoUpdateScale

`limit` returns the 0.75 it was made with, `type_name` is "clip_by_value" and `update_scale` is
null.

## ALimitThatIsNotPositiveAndFiniteIsRefused, APositiveFiniteBoundPasses

For 0, -1, infinity and NaN, `make` fails with `InvalidDescription`, "limit of a clip by value"
and "positive and finite", and `check_clip_bound` fails naming the bound it was given.
`check_clip_bound(0.5, ...)` is ok.

## NoSlotIsRefused

`make` over no slot fails with "'clip_by_value'" and "at least one parameter".

## TheReaderBuildsTheClipItsLimitStates

`{"limit": 2.0}` gives a transform named `K_CLIP_BY_VALUE_TYPE` that turns 5, -0.5 into 2, -0.5.

## TheReaderRefusesWhatItCannotBuild

An entry without "limit" fails naming "'limit'", one with "max" fails naming "'max'", and a
limit of -1 fails with "positive and finite"; each message names "entry 1".
