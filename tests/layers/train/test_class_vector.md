# tests/layers/train/test_class_vector.cpp

Suite: `Small_ClassVector`.

Tests `ClassVector` and `read_class_weights` of `class_vector.hpp`.

## MakeRefusesAnEmptyOrNonFiniteList

An empty list and an infinite value are refused.

## OnlyAPresentVectorDeclaresALeaf

The absent vector declares nothing; one of three values declares a [3] leaf.

## ClassWeightsAreOnePerClassAndAtLeastZero

Without the key the weights are absent. A list of another length or a negative weight is refused.
