# tests/core/optim/test_run_state_keeper.cpp


Suites: `Small_RunStateKeeper`.

Tests the shape of `Optim::RunStateKeeper` of `run_state_keeper.hpp`. Two static assertions hold
that the type is abstract and has a virtual destructor. `Optim::WeightEMA` is the keeper of this
module, and `tests/core/optim/test_weight_ema.cpp` covers what it lists and restores.

## TellingKeeper

Implements the interface with nothing to keep, and sets a flag when it is destroyed.

## AKeeperDestroyedThroughTheInterfaceRunsItsDestructor

A `TellingKeeper` held and reset through a `std::unique_ptr<Optim::RunStateKeeper>` sets its flag.
