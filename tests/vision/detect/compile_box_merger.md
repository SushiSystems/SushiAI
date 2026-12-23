# tests/vision/detect/compile_box_merger.cpp

A compile-only unit: it holds no test and the runner never lists it.

Asserts that `BoxMerger` of `modules/vision/detect/include/SushiAI/vision/detect/box_merger.hpp`
is abstract and has a virtual destructor. The behaviour of its two kinds is tested in
`test_box_merger_choice.cpp`.
