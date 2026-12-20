# tests/core/optim/compile_gradient_transform.cpp


Checks `Optim::GradientTransform` at compile time; the file holds no test case.

The assertions state that the type is abstract and has a virtual destructor, that `type_name`
returns a `std::string_view`, that `record` takes a `SushiBLAS::TaskRecorder&` and returns
`Result<std::size_t>`, that `update_scale` returns a `const SushiBLAS::Tensor*`, and that all
four members and `before_replay` are `noexcept`.
