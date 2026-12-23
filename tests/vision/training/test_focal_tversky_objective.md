# tests/vision/training/test_focal_tversky_objective.cpp

Suites: `Medium_FocalTversky`, `Small_FocalTverskyFactory`.

Tests `emit_focal_tversky` of `pixel_losses.hpp` and `make_focal_tversky_objective`. The loss cases
read four pixels of three classes, one of them ignored and one class absent, in FLOAT64 with seeded
logits.

### AtHalfWeightsAndGammaOneItEqualsSoftDice

Both weights at 0.5 and gamma 1 give the value of `emit_soft_dice`.

### AtTheDefaultsItEqualsTheHostEvaluation

At weights 0.3 and 0.7 and gamma 4/3 the graph equals the loss computed on the host.

### ItsGradientPassesTheJacobianCheck

`check_full_jacobian` over the logits passes at the defaults.

### ReadsTheWeightsOfTheSection

The factory keeps the three stated values and the objective's name is `focal_tversky`.

### RefusesUnusableWeightsAndUnknownKeys

Two weights of 0 and a gamma of 0 are refused, and an unknown key names the keys that are read.
