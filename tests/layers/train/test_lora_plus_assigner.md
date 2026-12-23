# tests/layers/train/test_lora_plus_assigner.cpp

Suites: `Small_LoraPlusAssigner`.

Tests `Train::LoraPlusAssigner` over `RoleGroupAssigner`.

## RaisesTheRateOfTheUpMatricesAlone

Both `lora_b` bindings move to one group whose rate is four times that of `lora_a`; the others stay.
