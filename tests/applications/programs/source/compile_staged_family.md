# tests/applications/programs/source/compile_staged_family.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`StagedFamily` of `staged_family.hpp` is an abstract `DetectionFamily`.

Its answers are tested through the two runs that use it: `test_vision_training_runs.cpp` drives the
anchor and anchor-free rows, which take their updates, run counts and compile count from it.
