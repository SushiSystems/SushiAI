# tests/layers/train/test_metric_sink.cpp


Suite: `Small_MetricSink`.

Tests the constants and the record of `metric_sink.hpp`. The sinks behind the interface are
tested in `test_jsonl_metric_sink.cpp` and `test_csv_metric_sink.cpp`.

## TheSplitsAndTheLossAreNamedAsAFileSpellsThem

The two splits are `train` and `validation` and the loss column is `loss`. A metric file a person
plots holds these three texts, so they are part of what a run writes and not free to change.

## ADefaultRecordCarriesNoLossAndNoMetric

A default `MetricRecord` has an empty loss, no metric, and an epoch and an update count of 0, so
a sink given a record that sets only some fields writes nothing for the rest.
