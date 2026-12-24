# tests/vision/training/compile_host_assignment.cpp


A compile-only unit: it holds no test and the runner never lists it.

Checks at build time that `HostAssignment` is abstract and has a virtual destructor. Its two
implementations are tested in `test_free_host_assignment.cpp` and
`test_yolox_host_assignment.cpp`.
