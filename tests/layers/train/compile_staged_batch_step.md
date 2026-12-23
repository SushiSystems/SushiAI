# tests/layers/train/compile_staged_batch_step.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`StagedBatchStep` of `staged_batch_step.hpp` is an abstract `BatchStep`, that `TrainingStep` and
`MicroBatchStep` implement it, and that `run_staged` and `lead` are `noexcept`.

The replays behind the interface are tested in `test_training_step.cpp`,
`test_micro_batch_step.cpp` and the detection steps of `tests/vision/training`.
