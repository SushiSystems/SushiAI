# tests/applications/programs/source/test_rate_find_program.cpp


Suites: `Small_SweepSpec`, `Small_RateFindFile`, `Medium_RateFindProgram`, `Small_RateFindPrint`.

Tests `sweep_spec`, `check_rate_find_file`, `find_rate_of_file` and `print_rate_find` of
`rate_find_program.hpp` over the tiny run of `tiny_run_files.hpp`: a model of 6 inputs, 8 hidden
units and 4 classes, `rings` in two batches of 8 rows, and `adamw`. The model holds
`6 * 8 + 8 + 8 * 4 + 4 = 92` learnable scalars.

## short_sweep

Five steps from `2^-12` to `2^-4` with a stop factor of `1e30`, so every step runs.

## AResumeBecomesTheWeights, TheWeightsOfAFileThatResumesNothingAreKept

A file that resumes `runs/last.sushi` gives a swept file whose weights are that path and whose
resume is empty. A file with weights and no resume keeps its weights.

## WhatARunWritesAndWatchesIsLeftOut

A file that states an average, an early stopping, a checkpoint policy, a spike guard, metric
sinks, a validation, a checkpoint, averaged weights, a checkpoint every epoch and
`save_on_signal` gives a swept file with none of them.

## AWarmupAndItsStartRatesAreLeftOut

A sweep sets each rate itself: the `warmup` of the file is left out, and each pattern rule loses
its `warmup_initial_lr` and keeps the rest.

## WhatAStepIsBuiltFromIsKept

The model path, the objective type, the optimizer type, the seed and a `grad_accum_steps` of 2
come through unchanged.

## AFileWithAClusterSectionIsRefused, AFileWithAnAveragedTeacherIsRefused, AFileWithTwoStartsIsRefused

`check_rate_find_file` refuses a file with a cluster section and one with an averaged teacher as
`Unsupported`, naming the file, and a file that states both weights and a resume as `InvalidDescription`.

## TheSweepOfTheTinyFileMeasuresEveryStep

The sweep of the tiny file returns five points, the first at `2^-12` and the last at `2^-4`,
did not end early and compiled its step once. The outcome names 92 learnable scalars, weights
that were initialised, the objective `cross_entropy` and the data `rings (2 x 8)`.

## AFileThatAccumulatesIsSweptUpdateByUpdate

With `grad_accum_steps` of 2 the sweep still returns five points from one compiled step: each
point is one update over two batches.

## ASweepWritesNoFile

The file names a checkpoint and a JSONL sink in a scratch folder. Behind the sweep neither file
exists.

## ASweepOutsideItsRangeIsRefusedBeforeTheFileIsBuilt

A sweep of one step over a file whose model path does not exist is `InvalidDescription` and
names `'steps'`: the sweep is checked before the model is read.

## TheCurveIsPrintedWithItsHeaderItsPointsAndItsSuggestion

`printed_outcome` holds three points and the suggestion (0.25, 0.5, 0.05). The text names the
file, the 92 scalars and the sweep, holds the row
`     1    2.5000e-01      2.000000      2.000000` for the first point and one for the third,
the three lines of the suggestion and `compiles: 1`, and says nothing of an early end.

## AnOutcomeWithoutASuggestionPrintsItsReason, AnEarlyEndIsPrinted

An outcome with no suggestion prints `no rate suggested:` and its reason, and no `suggested`
line. An outcome whose curve ended early prints `ended early after 3 of 5 steps`.
