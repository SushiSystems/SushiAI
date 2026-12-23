# tests/layers/train/test_evaluation_teacher.cpp

Suites: `Medium_EvaluationTeacher`.

Tests `Train::EvaluationTeacher` over an evaluation step that doubles its input.

## TheRoleHoldsTheOutputOfTheInputs

The role holds twice the inputs and its sample shape is that of the output.

## AnUnpublishedOutputIsRefused

A role naming an output the step lacks is refused.
