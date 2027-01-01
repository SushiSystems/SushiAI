# tests/core/autograd/rules/test_activation/test_rules.cpp


Suites: `Small_ActivationRules`, `Small_ActivationRuleRow` (one case per row of the table).

Tests the table `K_ACTIVATION_RULES`. What the rule computes for each activation is covered by
`rules/test_activation/test_gradients.cpp` and `test_backward.cpp`; this file pins the table itself.

## TheTableListsTheEightActivations

The table holds K_RELU, K_GELU, K_SIGMOID, K_TANH, K_LEAKY_RELU, K_SILU, K_MISH and
K_SOFTPLUS in that order, and each is declared differentiable in `Ops`.

## OneRuleServesTheActivation

The row points to `activation_backward`, and `Autograd::has_backward_rule` is true for its
operation.
