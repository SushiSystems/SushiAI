# tests/core/optim/test_rate_schedule_registry.cpp


Suites: `Small_RateScheduleRegistry`, `Small_RateScheduleRegistryTypes`.

Tests `K_SCHEDULE_REGISTRY` and `K_DEFAULT_SCHEDULE_TYPE` of `rate_schedule_registry.hpp`.

This file needs no device. `Small_RateScheduleRegistryTypes` runs each of its cases once for
every type, over a table of seven rows: the type, a section of it with the base rate 0.5, one
iteration and the rate of that iteration. Every rate in the table is exact in binary, so the
comparisons have a tolerance of 0.

| Type | Iteration | Rate | Why |
| --- | --- | --- | --- |
| `step` | 3 | 0.25 | One step at 3 of scale 0.5 |
| `cosine` | 1 | 0.25 | The first of two warm-up updates |
| `wsd` | 14 | 0.25 | Past 2 warm-up, 4 stable and 8 decay updates, at the final rate |
| `one_cycle` | 16 | 0.125 | The end of the cycle, 0.5 over a `final_div_factor` of 4 |
| `cosine_restarts` | 4 | 0.5 | The start of the second cycle of 4 |
| `linear` | 6 | 0.375 | Half way from the warm-up end at 2 to the decay end at 10, between 0.5 and 0.25 |
| `inverse_sqrt` | 16 | 0.25 | Four times the warm-up of 4 |

## section_from, find_entry

`section_from` parses JSON text as a section of a training file. `find_entry` returns the row
of the registry with a given type.

## TheRegistryNamesEachTypeOnce

The types of the rows are `step`, `cosine`, `wsd`, `one_cycle`, `cosine_restarts`, `linear` and
`inverse_sqrt`, in that order.

## TheDefaultTypeIsStep

`K_DEFAULT_SCHEDULE_TYPE` is "step".

## TheFactoryOfARowReadsASectionOfItsType

The `make` of the row reads the section of its type as a schedule whose `type_name()` is the
type, whose `base_rate()` is 0.5 and whose rate at the iteration is the one of the table.

## ASectionIsReadByTheRowOfItsType

`read_rate_schedule_section` over the same section returns a schedule of that type with that
rate.

## AWrittenSectionReadsBackAsTheSameCurve

`to_config()` of the schedule states the type, and the section reads back as a schedule of the
type with the same rate and the same `describe()` line.

## AFactoryRefusesASectionOfAnotherType

The `make` of every row refuses a section whose `type` is `staircase` with
`InvalidDescription` and "schedule 'type' is 'staircase'".
