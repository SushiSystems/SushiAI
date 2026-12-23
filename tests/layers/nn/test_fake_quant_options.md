# tests/layers/nn/test_fake_quant_options.cpp

Suite: `Small_FakeQuantOptions`.

## AcceptsTwoToEightBitsAndNoActivationGrid

Two weight bits with 0 activation bits pass: 0 leaves the input unquantised.

## RefusesAWidthOutsideTheRange

Nine weight bits and one activation bit are each refused as `InvalidDescription`, and the message
names which width it was.
