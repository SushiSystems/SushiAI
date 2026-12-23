# tests/layers/train/test_averaged_teacher.cpp

Suites: `Small_AveragedTeacher`.

Tests `Train::AveragedTeacher` over weights that record their entry and exit.

## AnUnboundTeacherRefuses

Without `bind`, `fill` is refused and names `ema`.

## TheTeacherRunsUnderTheAverage

The bound teacher runs between the entry and the exit.
