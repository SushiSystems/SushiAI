# tests/core/optim/test_linear_schedule_section.cpp


Suites: `Small_LinearScheduleSection`.

Tests `read_linear_schedule_section`, `write_linear_schedule_section`, `make_rate_schedule`
over a `LinearSchedule` and `make_linear_schedule`.

This file needs no device. The section most cases use states the base rate 0.5, a warm-up of
2, a total of 10 and the final rate 0.25. Its rates are compared with a tolerance of 0.

## make_schedule, section_from

`make_schedule` returns the schedule the section states. `section_from` parses JSON text as a
section of a training file.

## ReadsEveryFieldOfASection

The reader fills the four fields from the keys of their names.

## TheWriterStatesTheTypeAndEveryKey

A written section states `K_LINEAR_SCHEDULE_TYPE` as its type and holds `base_rate`,
`warmup_iterations`, `total_iterations` and `final_rate` with the values of the schedule.

## ASectionRoundTripsEveryField

A schedule with the base rate 0.0006 and the final rate 0.00006 goes through
`write_linear_schedule_section`, `Config::write_json`, `parse_json` and
`read_linear_schedule_section`, and the four fields read back equal to the ones written.

## AnEmptySectionReadsAsTheDefaults

`{}` reads with a base rate of 0, a warm-up of 0, a total of 0 and a final rate of 0.

## TheReaderRefusesAndNamesTheKey

The reader fails with `InvalidDescription` for the type `cosine` ("schedule 'type'",
"'cosine'", "the linear schedule states 'linear'"), the key `steps` ("schedule does not accept
'steps'", "'total_iterations'"), a `total_iterations` of 1.5 ("schedule 'total_iterations'",
"whole number"), a final rate above the base rate ("schedule: ", "above the base rate") and an
array in place of the section ("schedule must be an object").

## TheWriterRefusesWhatASectionCannotHold

The writer fails with `InvalidDescription` for a base rate of infinity ("schedule
'base_rate'", "finite") and for a final rate of 1 over a base rate of 0.5 ("schedule: ",
"above the base rate").

## AHeldScheduleGivesTheRatesAndTheSectionOfItsCurve

`make_rate_schedule` over the schedule returns one whose `type_name()` is "linear" and whose
`base_rate()` is 0.5. Its rate is 0.25 at iteration 1, half the warm-up, 0.375 at iteration 6,
the middle of the decay, and 0.25 at iteration 10. `describe()` equals the line of the curve,
and `to_config()` reads back with a total of 10 and the final rate 0.25.

## ASectionIsReadAsTheScheduleOfARun

`make_linear_schedule` over the section returns a schedule of the type "linear" whose rate at
iteration 6 is 0.375, and refuses a `total_iterations` of 1.5 as the reader does.
