# tests/core/optim/test_evaluation_weights.cpp


Suites: `Small_EvaluationWeights`.

Tests `Optim::with_evaluation_weights` of `evaluation_weights.hpp` over `TracingWeights`, an
`Optim::EvaluationWeights` that appends "enter;" and "leave;" to a trace and fails the calls it is
told to. The work of a case appends "work;". Two static assertions hold that the interface is
abstract and has a virtual destructor. `tests/core/optim/test_weight_ema.cpp` covers the
implementation of the interface by `Optim::WeightEMA`.

## refusal, TracingWeights, tracing_work

`refusal` returns `InvalidDescription` with the text it is given. `tracing_work(fails)` returns the
work of a case.

## TheWorkRunsBetweenTheEntryAndTheExit

The call succeeds and the trace is "enter;work;leave;".

## NestedWorkEntersOnce

Work run inside another entry of the same weights runs between one entry and one exit.

## NoWeightsRunTheWorkAlone

A null pointer in place of the weights succeeds with the trace "work;".

## AFailedEntryRunsNeitherTheWorkNorTheExit

Weights whose entry fails return that failure, and the trace is "enter;".

## FailedWorkStillLeavesAndReturnsItsOwnFailure

Work that fails over weights whose exit fails as well returns "work refused", and the trace is
"enter;work;leave;": the trained weights are written back before the failure is returned.

## AFailedExitBehindSuccessfulWorkIsReturned

Successful work over weights whose exit fails returns "exit refused".
