# tests/core/optim/test_clip_by_global_norm.cpp


Suite: `Small_ClipByGlobalNorm`.

Tests `Optim::ClipByGlobalNorm` and `Optim::make_clip_by_global_norm` on the fixture of
`transform_run.hpp`. The gradients are the legs 3 and 4 of a triangle of hypotenuse 5, so the
norm is exact and the tolerance of 4 float unit roundoffs covers the one division behind it.

## TheFactorHoldsTheNormOfEveryGradientToTheMaximum

Two slots hold 3 and 4, a norm of 5 over both. Clipped to 1, `record` reports 3 tasks, one norm
per slot and the fold; the tensor `update_scale` returns holds 0.2, and so does
`clip().applied_scale()`.

## TheGradientsAreLeftAsTheyAre

After the run the gradient still holds 3 and 4: the factor is for the update kernel to apply.

## ANormUnderTheMaximumGivesAFactorOfOne

Clipped to 10, the factor is exactly 1.

## TheNormIsTakenOfTheUnscaledGradients

The gradient 6, 8 run with an inverse loss scale of 0.5 has an unscaled norm of 5, so a
maximum of 1 gives 0.2 again.

## ItNamesItsTypeAndKeepsItsNorm

`type_name` is "clip_by_global_norm", and `clip()` reports the norm 2.5 and one gradient.

## WhatItCannotFoldIsRefused

`make` fails with `InvalidDescription` over no slot ("at least one parameter"), over a float32
and a float64 slot ("one element type" and both names), and for a norm of 0 ("positive and
finite").

## TheReaderBuildsTheClipItsMaxNormStates

`{"max_norm": 2.5}` over the gradient 3, 4 gives a transform named `K_CLIP_BY_GLOBAL_NORM_TYPE`
whose factor is exactly 0.5.

## TheReaderRefusesWhatItCannotBuild

An entry without "max_norm" fails naming "'max_norm'", one with "limit" fails naming "'limit'",
and a norm of 0 fails with "positive and finite"; each message names "entry 2".
