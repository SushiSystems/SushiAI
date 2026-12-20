# tests/layers/train/compile_sweep_step.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`SweepStep` of `sweep_step.hpp` is abstract, has a virtual destructor, and that `run()` is
`noexcept`: `sweep_rates` calls it in a loop that handles no exception.

The steps behind the interface are tested where they live: `TrainerSweepStep` in
`test_trainer_sweep_step.cpp`, and the sweep's use of a step in `test_lr_finder.cpp`.
