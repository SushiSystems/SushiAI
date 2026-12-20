# tests/layers/train/test_metric_sink_registry.cpp


Suite: `Small_MetricSinkRegistry`.

Tests `Train::K_METRIC_SINK_REGISTRY` and `Train::find_metric_sink` of `metric_sink_registry.hpp`.

## K_NAMES, written_on_building

`K_NAMES` is the one metric column, `accuracy`. `written_on_building` finds the row of a type,
builds its sink over a string stream with a fresh start, and returns what the stream holds.

## TheFinderReturnsTheRowOfAType

`find_metric_sink("csv")` returns a row whose type is `csv`.

## AnUnknownTypeListsEveryTypeTheTableHas

`"tensorboard"` is `InvalidDescription`; the message names it and both types of the table.

## TheJSONLRowBuildsASinkWithNoHeading, TheCSVRowBuildsASinkThatWritesItsHeading

The two rows build different sinks: the jsonl one leaves the stream empty, the csv one writes
`split,epoch,updates,loss,accuracy`. This is what tells the rows apart without naming their
classes.
