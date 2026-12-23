# tests/core/optim/compile_gradient_reduction.cpp


A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`GradientReduction` is a scoped enumeration whose `Mean` and `Sum` differ.

The file needs no device and runs nothing. `test_gradient_accumulator.md` covers what a release
makes of each.
