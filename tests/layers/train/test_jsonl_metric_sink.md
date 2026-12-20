# tests/layers/train/test_jsonl_metric_sink.cpp


Suite: `Small_JSONLMetricSink`.

Tests the sink `Train::make_jsonl_metric_sink` of `jsonl_metric_sink.hpp` builds, writing into a
string stream. The expected lines are written out by hand in the spelling `Config::write_json`
gives an object on one line: a space inside each brace, `": "` behind a key, `", "` between
members, and a line end.

## K_MEASURED, train_record, sink_over

`K_MEASURED` is the one metric each record carries, an accuracy of 0.75. `train_record` returns
the train record of epoch 3 behind 12 updates with the loss it is given. `sink_over` builds the
sink over a stream.

## BuildingTheSinkWritesNothing

A JSONL file has no heading, so neither a fresh nor a continued start writes anything.

## ARecordIsOneJSONObjectOnOneLine

The record with a loss of 0.5 is written as
`{ "split": "train", "epoch": 3, "updates": 12, "loss": 0.5, "accuracy": 0.75 }` and a line end.

## ARecordWithoutALossHasNoLossKey

A validation record whose loss is empty is written without the `loss` key.

## AValueThatIsNotFiniteIsWrittenAsNull

A NaN loss is written as `"loss": null`, since JSON has no spelling for it.

## EachRecordIsALineOfItsOwn

Two writes give two lines, the second behind the first.

## AStreamThatFailsIsReported

With the stream's fail bit set, `write` returns `InvalidFile` naming epoch 3.
