# tests/core/optim/test_clip_by_block_rms.cpp


Suite: `Small_ClipByBlockRMS`.

Tests `Optim::ClipByBlockRMS` and `Optim::make_clip_by_block_rms` on the fixture of
`transform_run.hpp`. The gradient 3, 4, 0, 0 has a norm of 5 over four elements, a root mean
square of 2.5; a threshold of 1 scales it by 0.4. The expected values are worked by hand and
compared within 16 float unit roundoffs, which covers the division and the product on values
up to 4.

## AGradientOverTheThresholdIsScaledDownToIt

The gradient becomes 1.2, 1.6, 0, 0, and `record` reports 2 tasks: the norm and the scaling.

## EachSlotIsJudgedByItsOwnRootMeanSquare

Beside it a slot of four elements of 0.5, a root mean square of 0.5, stays exactly as it was;
`record` reports 4 tasks.

## TheThresholdBoundsTheUnscaledGradient

The gradient 6, 8, 0, 0 run with an inverse loss scale of 0.5 has an unscaled root mean square
of 2.5 and becomes 2.4, 3.2, 0, 0.

## ADoubleGradientIsScaledToo

A float64 slot gives the same 1.2, 1.6, 0, 0.

## ItKeepsItsThresholdAndStatesNoUpdateScale

`threshold` returns 0.25, `type_name` is "clip_by_block_rms" and `update_scale` is null.

## WhatItCannotBoundIsRefused

`make` fails with `InvalidDescription` over no slot and for a threshold of 0 ("threshold of a
clip by block RMS", "positive and finite").

## TheReaderBuildsTheClipItsThresholdStates, TheReaderRefusesWhatItCannotBuild

`{"threshold": 1.0}` gives a transform named `K_CLIP_BY_BLOCK_RMS_TYPE` that scales the gradient
as above. An entry without "threshold" fails naming "'threshold'" and one with "limit" fails
naming "'limit'"; each message names "entry 0".
