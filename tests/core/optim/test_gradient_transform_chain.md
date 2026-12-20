# tests/core/optim/test_gradient_transform_chain.cpp


Suites: `Small_GradientTransformChain`, `Medium_GradientTransformChainFatal`.

Tests `Optim::GradientTransformChain` over `JournalTransform`, a transform of this file that
records no task, writes each call into a journal, reports a stated task count and fails when
told to. The fixture records the chain with `Detail::record_and_run` on a
`HostExecutionBackend`.

## AnEmptyChainRecordsNothing

A chain with no transform returns 0 from `record` and has size 0.

## TheTransformsAreRecordedInTheOrderTheyWereAdded

Two transforms that report 2 and 3 tasks give 5, and the journal holds their names in the order
they were added.

## AFailingTransformEndsTheRecording

With a failing transform in the middle of three, `record` returns its `Unsupported` status and
the journal holds the first two names only.

## EveryTransformIsHandedTheScaleOfTheReplay

`before_replay(0.25)` reaches both transforms of a chain with the same value.

## ATransformIsReadByItsPosition

`size` is 2 and `at(0)` and `at(1)` return the transforms in the order they were added.

## ANullTransformIsRefused

`add(nullptr)` fails with `InvalidDescription` and "null transform", and the size stays 0.

## APositionBehindTheLastIsFatal

`at(1)` on a chain of one stops the process with "1 gradient transforms" and "no transform 1".
