# tests/core/optim/test_one_cycle_schedule_section.cpp


Suites: `Small_OneCycleScheduleSection`.

Tests `read_one_cycle_schedule_section`, `write_one_cycle_schedule_section`,
`make_rate_schedule` over a `OneCycleSchedule` and `make_one_cycle_schedule`.

This file needs no device. The section most cases use states the base rate 0.5, a total of 16,
a `pct_start` of 0.25, a `div_factor` of 2 and a `final_div_factor` of 4, so the cycle starts at
0.25, peaks at iteration 4 and ends at 0.125. Its rates are compared with a tolerance of 0.

## make_schedule, section_from

`make_schedule` returns the schedule the section states. `section_from` parses JSON text as a
section of a training file.

## ReadsEveryFieldOfASection

The reader fills the five fields from the keys of their names.

## TheWriterStatesTheTypeAndEveryKey

A written section states `K_ONE_CYCLE_SCHEDULE_TYPE` as its type and holds `base_rate`,
`total_iterations`, `pct_start`, `div_factor` and `final_div_factor` with the values of the
schedule.

## ASectionRoundTripsEveryField

A schedule with the base rate 0.0006, a `pct_start` of 0.3, a `div_factor` of 25 and a
`final_div_factor` of 10000 goes through `write_one_cycle_schedule_section`,
`Config::write_json`, `parse_json` and `read_one_cycle_schedule_section`, and the five fields
read back equal to the ones written.

## AKeyLeftOutKeepsTheDefaultOfItsField

`{"base_rate": 0.5, "total_iterations": 16}` reads with a `pct_start` of 0.3, a `div_factor` of
25 and a `final_div_factor` of 10000.

## TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `cosine` ("schedule 'type'",
"'cosine'", "the one_cycle schedule states 'one_cycle'"), the key `warmup_iterations`
("schedule does not accept 'warmup_iterations'", "'pct_start'"), a `total_iterations` of 1.5
("schedule 'total_iterations'", "whole number"), a `pct_start` of 1.5 ("schedule: ",
"pct_start of 1.5"), a section without `total_iterations` ("schedule: ", "cycle of 0
iterations") and an array in place of the section ("schedule must be an object").

## TheWriterRefusesWhatASectionCannotHold

The writer fails with `InvalidDescription` for a base rate of infinity ("schedule
'base_rate'", "finite"), a `final_div_factor` of infinity ("schedule 'final_div_factor'",
"finite") and a `div_factor` of 0.5 ("schedule: ", "div_factor of 0.5").

## AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve

`make_rate_schedule` over the schedule returns one whose `type_name()` is "one_cycle" and whose
`base_rate()` is 0.5. Its rate is 0.25 at iteration 0, 0.5 at iteration 4 and 0.125 at
iteration 16. `describe()` equals the line of the curve, and `to_config()` reads back with a
total of 16 and a `pct_start` of 0.25.

## ASectionIsReadAsTheScheduleOfARun

`make_one_cycle_schedule` over the section returns a schedule of the type "one_cycle" whose
rate at iteration 16 is 0.125, and refuses a section without `total_iterations` as the reader
does.
