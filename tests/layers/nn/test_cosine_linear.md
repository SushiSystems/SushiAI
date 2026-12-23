# tests/layers/nn/test_cosine_linear.cpp

Suites: `Medium_CosineLinear`, `Small_CosineLinear`.

Tests `NN::CosineLinear` over two rows of three features and two prototypes.

## EachOutputIsTheCosineToAPrototype

Every output equals the cosine of its row and its prototype computed on the host, for rows and prototypes of different lengths.

## DeclaresItsPrototypesAndRefusesAnotherWidth

The layer declares a [classes, width] weight and `output_shape` refuses another width.
