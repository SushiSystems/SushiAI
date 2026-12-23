# tests/core/data/compile_batch_transform.cpp

A compile-only unit: it holds no test and the runner never lists it. It checks at build time that
`Data::BatchTransform` has a virtual destructor, so a transform held by a base pointer is destroyed
as its own type.
