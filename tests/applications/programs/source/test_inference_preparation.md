# tests/applications/programs/source/test_inference_preparation.cpp

Suite: `Medium_InferencePreparation`, in `sushiai_programs_tests`.

Tests `prepare_inference` of `inference_preparation.hpp` over the `tiny_yolo` fixture, with a weight
file that no file stands behind.

## AWeightFileThatDoesNotExistRefusesTheBuild

A request with no hooks loads its state from the weight file, so the build is refused.

## TheFillHookRunsOnceInPlaceOfTheWeightLoad

A request with a fill hook that initialises the state builds with the missing weight file, and the
hook ran once.

## AnAdapterTheWeightFileLeavesOutStartsAsDeclared

The state of the plain model is saved to a file. A model with a low-rank pair on every layer that
loads that file holds the same adapter values as one that `NN::initialize` drew.

## TheWrapHookServesTheDatasetItReturns

A request whose wrap hook hides the `fit` role builds a `PreparedInference` whose dataset lists no
`fit` target.

## AReportWithoutViewsReadsAFoldedState

The model lists a convolution, a batch normalisation of epsilon 0.5 and a head. The build folds the
normalisation into the convolution, which scales every filter by 1 / sqrt(1.5). The case compares the state the report reads with the drawn values and expects a change.

## AReportWithViewsReadsTheStateAsItWasLoaded

Each view of `--tta` traces the model again and normalises over the same state. A folded state
would be normalised twice, so a request with views leaves every value as it was drawn.
