# tests/applications/programs/source/compile_stop_request.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`StopRequest` of `stop_request.hpp` is abstract, has a virtual destructor, and that
`is_requested()` is `noexcept`: the epoch loop asks it behind every update and handles no
exception there.

The stop requests behind the interface are tested where they live: `SignalStopRequest` in
`test_signal_stop_request.cpp`, and the loop's use of a request in `test_epoch_loop.cpp`.
