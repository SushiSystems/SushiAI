# tests/applications/programs/source/test_teacher_build.cpp

Suites: `Medium_TeacherBuild`, `Small_TeacherBuild`.

Tests the builders of `teacher_build.hpp`.

## AFrozenTeacherFillsItsRoleWithItsOutput

A teacher built from files whose weights are zero fills its role with its bias.

## AnAveragedTeacherStatesTheShapesOfTheOutputs

The role has the output's sample shape; a missing output is refused.
