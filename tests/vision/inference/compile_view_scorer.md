# tests/vision/inference/compile_view_scorer.cpp

A compile-only unit: it holds no test and the runner never lists it.

Asserts that `ViewScorer` of `view_scorer.hpp` is abstract and has a virtual destructor. Its step-backed kind
is tested in `test_step_views.cpp`, and the merging over it in `test_test_time_augmentation.cpp`.
