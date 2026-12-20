# tests/core/optim/test_update_gate.cpp


Suites: `Small_UpdateGate`.

Tests the shape of `Optim::UpdateGate` of `update_gate.hpp`. Four static assertions hold that the
type is abstract, has a virtual destructor, is a base of `Optim::LossScaler`, and that
`LossScaler` is final. `tests/core/optim/test_weight_ema.cpp` covers what a gate does to the
average that reads it.

## StubGate

Implements the interface over an empty tensor and returns the flag it was built with.

## AGateReadThroughTheInterfaceAnswersAsItsType

Two `StubGate`s, one built skipping and one not, read through `const Optim::UpdateGate&`, return
true and false from `last_step_skipped()`.
