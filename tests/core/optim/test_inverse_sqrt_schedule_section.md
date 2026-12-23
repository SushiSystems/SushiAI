# tests/core/optim/test_inverse_sqrt_schedule_section.cpp


Suites: `Small_InverseSqrtScheduleSection`.

Tests `read_inverse_sqrt_schedule_section`, `write_inverse_sqrt_schedule_section`,
`make_rate_schedule` over an `InverseSqrtSchedule` and `make_inverse_sqrt_schedule`.

This file needs no device. The section most cases use states the base rate 0.5, a warm-up of 4
and the final rate 0.125. Its rates are compared with a tolerance of 0.

## make_schedule, section_from

`make_schedule` returns the schedule the section states. `section_from` parses JSON text as a
section of a training file.

## ReadsEveryFieldOfASection

The reader fills the three fields from the keys of their names.

## TheWriterStatesTheTypeAndEveryKey

A written section states `K_INVERSE_SQRT_SCHEDULE_TYPE` as its type and holds `base_rate`,
`warmup_iterations` and `final_rate` with the values of the schedule.

## ASectionRoundTripsEveryField

A schedule with the base rate 0.0006 and the final rate 0.00006 goes through
`write_inverse_sqrt_schedule_section`, `Config::write_json`, `parse_json` and
`read_inverse_sqrt_schedule_section`, and the three fields read back equal to the ones written.

## AKeyLeftOutKeepsTheDefaultOfItsField

`{"base_rate": 0.5, "warmup_iterations": 4}` reads with a final rate of 0.

## TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `cosine` ("schedule 'type'",
"'cosine'", "the inverse_sqrt schedule states 'inverse_sqrt'"), the key `total_iterations`
("schedule does not accept 'total_iterations'", "'warmup_iterations'"), a `warmup_iterations`
of 1.5 ("schedule 'warmup_iterations'", "whole number"), a section without
`warmup_iterations` ("schedule: ", "warm-up of 0 iterations") and an array in place of the
section ("schedule must be an object").

## TheWriterRefusesWhatASectionCannotHold

The writer fails with `InvalidDescription` for a base rate of infinity ("schedule
'base_rate'", "finite") and for a final rate of 1 over a base rate of 0.5 ("schedule: ",
"above the base rate").

## AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve

`make_rate_schedule` over the schedule returns one whose `type_name()` is "inverse_sqrt" and
whose `base_rate()` is 0.5. Its rate is 0.25 at iteration 2, half the warm-up, 0.5 at iteration
4, 0.25 at iteration 16 and 0.125 at iteration 256, where the fall alone gives 0.0625.
`describe()` equals the line of the curve, and `to_config()` reads back with a warm-up of 4 and
the final rate 0.125.

## ASectionIsReadAsTheScheduleOfARun

`make_inverse_sqrt_schedule` over the section returns a schedule of the type "inverse_sqrt"
whose rate at iteration 16 is 0.25, and refuses a section without `warmup_iterations` as the
reader does.
