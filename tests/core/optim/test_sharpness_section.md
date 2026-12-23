# tests/core/optim/test_sharpness_section.cpp

Suite: `Small_SharpnessSection`.

Tests `Optim::read_sharpness_section` of `sharpness_section.hpp`, the reader of the training
file's `"sam"` value.

## ANullValueStatesNoSam

A file without the key reads as no options.

## AnEmptyObjectTakesTheDefaults

An empty object gives a radius of 0.05 and a plain, not adaptive, perturbation.

## AnObjectStatesTheRadiusAndTheScaling

`"rho"` and `"adaptive"` fill their options.

## AnUnknownKeyIsRefused

A key `"radius"` fails with `InvalidDescription` and its name.

## ANegativeRadiusIsRefused

A radius of -0.1 fails with `InvalidDescription` and the name `rho`.
