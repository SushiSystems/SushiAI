# tests/core/optim/test_adaptive_gradient_clip.cpp


Suite: `Small_AdaptiveGradientClip`.

Tests `Optim::AdaptiveGradientClip` and `Optim::make_adaptive_gradient_clip` on the fixture of
`transform_run.hpp`. Unless a case says otherwise the clip lets a unit's gradient norm reach
half the norm of its weight. The values are the 3-4-5 triangle and its multiples: a weight of
norm 5 bounds the gradient at 2.5, a gradient of norm 10 is scaled by 0.25, and every operand
and result is exact in float32, so the comparisons are exact.

## AUnitOverItsShareIsScaledDownAndAnotherStays

A `[2, 2]` slot with units along axis 0. The first unit has the weight 3, 4 and the gradient
6, 8, which becomes 1.5, 2. The second has the weight 1, 0 and the gradient 0.125, 0.25, a norm
of about 0.28 under the bound of 0.5, and stays. `record` reports 3 tasks, and the weight is
not written.

## TheUnitsFollowTheUnitAxis

The same numbers laid out along axis 1: the columns are the units, and the result is
1.5, 0.125, 2, 0.25.

## AVectorIsOneUnit

A slot of one axis with the weight 3, 4 and the gradient 6, 8 becomes 1.5, 2.

## AZeroWeightCountsAsTheFloor

With `eps` 5 a weight of 0, 0 counts as a norm of 5, so the gradient 3, 4 is bounded at 2.5 and
becomes 1.5, 2.

## TheBoundJudgesTheUnscaledGradient

Run with an inverse loss scale of 0.5, the gradient 12, 16 has an unscaled norm of 10 and is
scaled by 0.25 to 3, 4.

## ADoubleSlotIsClippedToo

A float64 slot gives the same 1.5, 2.

## ItKeepsItsOptionsAndStatesNoUpdateScale

`options` returns the clipping 0.5 and the default `eps` of 1e-3; `type_name` is
"adaptive_grad_clip" and `update_scale` is null.

## WhatItCannotBoundIsRefused

`make` fails with `InvalidDescription` over no slot, for the default clipping of 0 ("clipping of
an adaptive gradient clip"), for an `eps` of 0 ("eps of an adaptive gradient clip") and for a
slot whose unit axis its shape does not have ("unit axis 2").

## TheReaderBuildsTheClipItsKeysState, TheReaderRefusesWhatItCannotBuild

`{"clipping": 0.5, "eps": 5.0}` gives a transform named `K_ADAPTIVE_GRADIENT_CLIP_TYPE` that
clips a zero weight's gradient as above. An entry without "clipping" fails with "entry 3 has no
'clipping'", one with "floor" fails naming "'floor'", and a clipping of -1 fails with "positive
and finite".
