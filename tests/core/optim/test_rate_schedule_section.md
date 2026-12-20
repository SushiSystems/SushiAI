# tests/core/optim/test_rate_schedule_section.cpp


Suites: `Small_RateScheduleSection`.

Tests that the schedule of a run is written as the section of its own type.

This file needs no device. `test_rate_schedule.cpp` covers reading by type, a section without
a type, the refusals of the reader and the cosine round trip, so this file pins the writer's
side for the step type and the refusal of a curve its section cannot hold.

## AStepScheduleIsWrittenAsStep

A step schedule held by `make_rate_schedule` is written with the type "step". The section reads
back as a schedule of the type "step" with the base rate 0.5, the rate 0.5 at iteration 2 and
the rate 0.25 at iteration 3, where its one step applies.

## ACosineScheduleIsWrittenAsCosine

A cosine schedule held by `make_rate_schedule` is written with the type
`K_COSINE_SCHEDULE_TYPE`.

## ACurveItsSectionCannotHoldIsNotHeld

`make_rate_schedule` refuses a step schedule with an infinite base rate with
`InvalidDescription` naming "'base_rate'" and "finite", so no schedule exists whose section
cannot be written.
