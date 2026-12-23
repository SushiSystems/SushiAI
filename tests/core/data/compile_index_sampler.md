# tests/core/data/compile_index_sampler.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`Data::IndexSampler` has a virtual destructor, so a sampler held by a base pointer is destroyed as
its own type.
