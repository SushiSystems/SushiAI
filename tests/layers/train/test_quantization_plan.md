# tests/layers/train/test_quantization_plan.cpp

Suites: `Small_QuantizationPlan` and `Medium_QuantizationFitted`.

## AnEmptyBlockStatesEightBitsForEveryLayer

`{}` gives 8-bit per-channel weights and 8-bit activations over `*`, fitted by min and max.

## ReadsTheStatedNumbers

Every key is stated once and read back.

## RefusesWhatItCannotUse

An unknown key, 16 weight bits and the method `entropy` are each refused.

## RefusesATargetItCannotQuantise

A target naming no layer is refused, and so is a layer that already holds a LoRA pair.

## RefusesAModelUntilItsScalesAreFitted

`check_quantization_fitted` names the first layer of a two-row model before any calibration and
succeeds after one batch is observed and fitted; `layer_count` is 2.
