# tests/applications/programs/source/test_validation_pass.cpp


Suite: `Medium_ValidationPass`.

Tests `Apps::ValidationPass` over the tiny run: `prepare_run` builds the setup, and the pass is
made from a second parse of the same file with a `validation` block of `rings` in two batches.
No update runs, so the weights are those the model started with.

## prepare_tiny, pass_of, CountingWeights

`prepare_tiny(rows, every_epochs)` returns the prepared run and the file with its validation.
`pass_of` builds the pass over the setup of that run. `CountingWeights` is an
`Optim::EvaluationWeights` that counts its entries and exits and changes no tensor.

## APassIsDueAtEachMultipleOfItsInterval

With `every_epochs` of 2 the pass is due at epochs 2 and 4 and not at 1 or 3.

## APassMeasuresTheMetricOfTheObjective

A pass returns one metric, `accuracy`, the one the cross entropy objective measures, and its value
lies in [0, 1]. The value itself depends on the initial weights, so the case bounds it;
`tests/layers/train/test_validation_runner.cpp` checks an accuracy against a count made by hand.

## ASecondPassOverUnchangedWeightsMeasuresTheSame

Two passes with no update between them return the same accuracy: a pass reads every batch from
the start and leaves the model as it found it.

## APassEntersAndLeavesTheWeightsItIsGiven

A pass built with evaluation weights enters them once and leaves them once in one run, which is
what `use_ema` relies on to write the averaged weights in and the trained ones back.

## DataOfAnotherBatchSizeIsRefused

Validation batches of 4 against training batches of 8 are `InvalidDescription` naming both sizes
and `'batch_size'`.
