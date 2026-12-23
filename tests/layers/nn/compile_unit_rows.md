# tests/layers/nn/compile_unit_rows.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`unit_rows` of `unit_rows.hpp` is `noexcept`.

Its values are tested where it is used: `test_cosine_linear.cpp` compares each output with the
cosine computed on the host, and `test_contrastive_objective.cpp` checks the gradient of the
contrastive loss through it against central differences.
