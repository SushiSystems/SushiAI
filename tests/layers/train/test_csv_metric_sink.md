# tests/layers/train/test_csv_metric_sink.cpp


Suite: `Small_CSVMetricSink`.

Tests `Train::CSVMetricSink` of `csv_metric_sink.hpp`, writing into a string stream. The expected
rows are written out by hand: the four fixed columns `split`, `epoch`, `updates`, `loss`, then one
column per metric name the sink was built with, each number in its shortest decimal spelling.

## K_COLUMNS, names_of, sink_over, record_of

`K_COLUMNS` holds the metric columns `accuracy` and `f1`. `names_of` views an array of names as
the span `make` takes. `sink_over` builds a sink with those columns. `record_of` returns the
record of a split at epoch 3 behind 12 updates.

## AFreshSinkWritesTheHeadingRow, AContinuedSinkWritesNoHeadingRow

A fresh start writes `split,epoch,updates,loss,accuracy,f1`. A continued start writes nothing,
since the file it appends to has the row.

## ARecordIsOneRowUnderTheColumns

A record that lists `f1` before `accuracy` is written as `train,3,12,0.5,0.75,0.25`: the values
follow the columns, not the record's order.

## AValueARecordLacksIsLeftEmpty

A validation record with no loss and no accuracy is `validation,3,12,,,0.25`.

## AValueThatIsNotFiniteIsLeftEmpty

A NaN loss and an infinite accuracy give `train,3,12,,,0.25`.

## AMetricWithNoColumnIsRefused

A record that measured `recall` is `InvalidDescription` naming the metric and the split, and
nothing is written.

## AStreamThatFailsIsReported

With the stream's fail bit set, `write` returns `InvalidFile` naming epoch 3.

## AMetricNamedLikeAFixedColumnIsRefused, AMetricListedTwiceIsRefused, AMetricNameWithACommaIsRefused, AMetricWithAnEmptyNameIsRefused

`make` returns `InvalidDescription` for the names `epoch` (a fixed column), a repeated `accuracy`,
`top,5` and the empty name. The first case also checks that no heading row was written.
