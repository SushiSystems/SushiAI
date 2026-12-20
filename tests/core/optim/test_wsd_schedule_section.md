# tests/core/optim/test_wsd_schedule_section.cpp


Suites: `Small_WSDScheduleSection`.

Tests `read_wsd_schedule_section`, `write_wsd_schedule_section`, `make_rate_schedule` over a
`WSDSchedule` and `make_wsd_schedule`.

This file needs no device. The section most cases use states the base rate 0.5, a warm-up of 2,
4 stable updates, a decay of 8 with the shape `sqrt` and the final rate 0.25. Its rates are
compared with a tolerance of 0.

## make_schedule, section_from

`make_schedule` returns the schedule the section states. `section_from` parses JSON text as a
section of a training file.

## ReadsEveryFieldOfASection

The reader fills the six fields from the keys of their names; `decay_shape` reads as
`DecayShape::Sqrt`.

## TheWriterStatesTheTypeAndEveryKey

A written section states `K_WSD_SCHEDULE_TYPE` as its type and holds the six keys with the
values of the schedule; `decay_shape` is the string "sqrt".

## ASectionRoundTripsEveryField

A schedule with the base rate 0.0006, the final rate 0.00006 and the cosine shape goes through
`write_wsd_schedule_section`, `Config::write_json`, `parse_json` and
`read_wsd_schedule_section`, and the six fields read back equal to the ones written.

## AKeyLeftOutKeepsTheDefaultOfItsField

`{"base_rate": 0.5, "decay_iterations": 8}` reads with a warm-up of 0, a stable stretch of 0,
the linear shape and a final rate of 0.

## TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `cosine` ("schedule 'type'",
"'cosine'", "the wsd schedule states 'wsd'"), the key `total_iterations` ("schedule states the
key 'total_iterations'", "'decay_iterations'"), a `stable_iterations` of 1.5 ("schedule
'stable_iterations'", "whole number"), the shape `exponential` ("schedule 'decay_shape' is
'exponential'" and the three shapes in double quotes), a `decay_shape` of 2 ("schedule
'decay_shape'", "string"), a section without `decay_iterations` ("schedule: ", "decay of 0
iterations") and an array in place of the section ("schedule must be an object").

## TheWriterRefusesWhatASectionCannotHold

The writer fails with `InvalidDescription` for a base rate of infinity ("schedule
'base_rate'", "finite") and for a final rate of 1 over a base rate of 0.5 ("schedule: ",
"above the base rate").

## AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve

`make_rate_schedule` over the schedule returns one whose `type_name()` is "wsd" and whose
`base_rate()` is 0.5. Its rate is 0.25 at iteration 1, half the warm-up, 0.5 at iteration 6,
where the decay starts, and 0.25 at iteration 14, where it has ended. `describe()` equals the
line of the curve, and `to_config()` reads back with the shape `sqrt` and a decay of 8.

## ASectionIsReadAsTheScheduleOfARun

`make_wsd_schedule` over the section returns a schedule of the type "wsd" whose rate at
iteration 1 is 0.25, and refuses a section without `decay_iterations` as the reader does.
