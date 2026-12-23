# tests/layers/train/compile_batch_fed.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`BatchFed` of `batch_fed.hpp` is an interface, that the cross entropy and distillation objectives
implement it and that `Objective::batch_fed` is `noexcept`.

What a feed writes is tested by each objective's own file, and `is_fed_by_batch` through
`test_sum_objective.cpp`, which refuses a term that no batch feeds.
