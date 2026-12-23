# tests/applications/programs/source/test_objective_validation_pass.cpp


Suite: `Medium_ObjectiveValidationPass`.

Tests the pass `Apps::objective_validation_form` builds, over the tiny run and through the fixture
of `validated_tiny_run.hpp`, which `test_validation_pass.md` describes.

## APassMeasuresTheMetricOfTheObjective

A pass returns one metric, `accuracy`, the one the cross entropy objective measures, and its value
lies in [0, 1]. The value itself depends on the initial weights, so the case bounds it;
`tests/layers/train/test_validation_runner.cpp` checks an accuracy against a count made by hand.

## ASecondPassOverUnchangedWeightsMeasuresTheSame

Two passes with no update between them return the same accuracy: a pass reads every batch from
the start and leaves the model as it found it.
