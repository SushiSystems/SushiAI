# tests/layers/train/test_freeze_rules.cpp


Suites: `Small_FreezeRules`, `Medium_FrozenParameters`.

Tests the `"freeze"` rules of `freeze_rules.hpp` and a training step over a model with a frozen
layer. The small cases read JSON sections and names and need no engine. The medium case compiles
a Linear, ReLU, Linear classifier on the CPU SYCL device through `EngineTest`.

## The rules

A string entry freezes in every epoch; a rule with `until_epoch` holds before that epoch and not
from it on, which the queries at epochs 2 and 3 cover. A null section reads as no rule, the form
of a file with no `"freeze"` key. A warmup on a rule that never thaws and a pattern that names no
parameter are refused, each naming what it refuses.

## AFrozenLayerTakesNoSlotAndNoGradientAndKeepsItsValues

The first trace declares the parameters the rule `0.*` names, and `apply_freeze_rules` freezes
the first layer before the second trace. The case expects no gradient value for the frozen
bindings, a slot for each parameter of the last layer alone, and after one SGD step the frozen
weights unchanged while the trained weights moved. The oracle of "unchanged" is the bytes read
back before the step.

## ATrainableParameterWithoutAGradientIsRefused

A built graph whose `2.weight` binding holds no gradient is refused by `bind_parameters` with
`InvalidDescription`, naming the parameter.
