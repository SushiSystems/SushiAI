# tests/core/graph/test_parameter_narrowing.cpp


Suites: `Small_ParameterNarrowing`.

Tests `Graph::narrow_parameters` on a product of an input and a weight that one cast narrows.

## AWeightThatOnlyACastReadsTakesItsType

The leaf becomes HALF, the cast is gone and the product reads the leaf.

## AWeightThatIsAlsoReadWideKeepsItsType

An exponential reads the FLOAT32 weight too, so neither the leaf nor the cast changes.

## AnObservedWeightOrCastKeepsItsType

Something outside the graph reads the weight, or the cast's result, by id, so the pass leaves both.
