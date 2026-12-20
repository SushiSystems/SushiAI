# tests/applications/programs/source/test_footprint_remedies.cpp


Suite: `Small_FootprintRemedies`.

Tests `suggest_remedies` of `footprint_remedies.hpp` over footprints and training files built by
hand. Each remedy is one sentence, and the sentences come in the order of the table:
a smaller batch, half precision, recomputed column matrices, a one-buffer optimizer, no average.

## AFootprintNothingLowersGetsNoRemedy

368 bytes of parameters, of gradients and of optimizer state, no arena and no kept state: no
remedy applies.

## AnArenaSuggestsASmallerBatchAndHalfPrecision

`with_an_arena` holds one arena of 2048 bytes. A file that states no precision gets two
sentences: the first names `"grad_accum_steps"` and `2.00 KiB (2048 bytes)`, the second
`"precision": "fp16"`.

## AFileThatStatesItsPrecisionIsNotToldToStateOne

The same footprint with `"precision": "fp16"` in the file gets the first sentence only.

## AFileThatKeepsItsColumnMatricesIsToldToRecomputeThem

`"rematerialise": "off"` gets the sentence that names `"rematerialise": "im2col"`.

## AFileThatRecomputesItsColumnMatricesGetsNoRemedy

A file that states `"im2col"` gets no sentence.

## StateAboveTheParametersSuggestsAOneBufferOptimizer

736 bytes of optimizer state over 368 bytes of parameters, the two moments of `adamw`, get the
sentence that names `"lion"` and the 368 bytes it saves.

## TheAverageOfAFileIsNamedWithItsBytes, KeptStateOfAFileWithoutAnAverageIsNoRemedy

368 bytes of kept state in a file with `ema` give `a run without "ema" holds 368 bytes less`.
The same bytes in a file without `ema` give nothing: another keeper holds them.
