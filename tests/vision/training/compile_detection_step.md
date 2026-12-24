# tests/vision/training/compile_detection_step.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`DetectionStep` of `detection_step.hpp` is an interface and that `AnchorTrainingStep` and
`TwoPassDetectionStep` implement it.

What each method does is tested by `test_anchor_training_step.cpp` and
`test_two_pass_detection_step.cpp`.
