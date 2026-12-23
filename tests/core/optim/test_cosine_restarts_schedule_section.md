# tests/core/optim/test_cosine_restarts_schedule_section.cpp


Suites: `Small_CosineRestartsScheduleSection`.

Tests `read_cosine_restarts_schedule_section`, `write_cosine_restarts_schedule_section`,
`make_rate_schedule` over a `CosineRestartsSchedule` and `make_cosine_restarts_schedule`.

This file needs no device. The section most cases use states the base rate 0.5, a warm-up of
2, a first cycle of 4, a multiplier of 2 and the final rate 0.25, so its cycles start at
iterations 2 and 6 and last 4 and 8 updates. Its rates are compared with a tolerance of 0.

## make_schedule, section_from

`make_schedule` returns the schedule the section states. `section_from` parses JSON text as a
section of a training file.

## ReadsEveryFieldOfASection

The reader fills the five fields from the keys of their names.

## TheWriterStatesTheTypeAndEveryKey

A written section states `K_COSINE_RESTARTS_SCHEDULE_TYPE` as its type and holds `base_rate`,
`warmup_iterations`, `first_cycle_iterations`, `cycle_multiplier` and `final_rate` with the
values of the schedule.

## ASectionRoundTripsEveryField

A schedule with the base rate 0.0006 and the final rate 0.00006 goes through
`write_cosine_restarts_schedule_section`, `Config::write_json`, `parse_json` and
`read_cosine_restarts_schedule_section`, and the five fields read back equal to the ones
written.

## AKeyLeftOutKeepsTheDefaultOfItsField

`{"base_rate": 0.5, "first_cycle_iterations": 4}` reads with a warm-up of 0, a multiplier of 1
and a final rate of 0.

## TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `cosine` ("schedule 'type'",
"'cosine'", "the cosine_restarts schedule states 'cosine_restarts'"), the key
`total_iterations` ("schedule does not accept 'total_iterations'",
"'first_cycle_iterations'"), a `cycle_multiplier` of 1.5 ("schedule 'cycle_multiplier'",
"whole number"), a section without `first_cycle_iterations` ("schedule: ", "first cycle of 0
iterations") and an array in place of the section ("schedule must be an object").

## TheWriterRefusesWhatASectionCannotHold

The writer fails with `InvalidDescription` for a base rate of infinity ("schedule
'base_rate'", "finite") and for a multiplier of 0 ("schedule: ", "cycle multiplier of 0").

## AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve

`make_rate_schedule` over the schedule returns one whose `type_name()` is "cosine_restarts"
and whose `base_rate()` is 0.5. Its rate is 0.25 at iteration 1, half the warm-up, 0.5 at
iterations 2 and 6, where a cycle starts, and 0.375 at iterations 4 and 10, the middles of the
two cycles. `describe()` equals the line of the curve, and `to_config()` reads back with a
first cycle of 4 and a multiplier of 2.

## ASectionIsReadAsTheScheduleOfARun

`make_cosine_restarts_schedule` over the section returns a schedule of the type
"cosine_restarts" whose rate at iteration 6 is 0.5, and refuses a section without
`first_cycle_iterations` as the reader does.
