# tests/layers/train/test_carried_run_state.cpp


Suites: `Medium_CarriedRunState`.

Tests `CarriedRunState` of `carried_run_state.hpp`, which moves a run's weights and optimizer
state into a step rebuilt at a thaw. Both cases compile a Linear, ReLU, Linear classifier on the
CPU SYCL device and train it one SGD step with momentum, so the file is medium.

## Trained, prepare, train_once, carry

`prepare` builds a run from its own seed, freezing the parameters its pattern matches. `carry`
takes the state of one run over its optimizer and restores it into the other. The oracle of both
cases is the state read back from the source run before the copy.

## ARebuiltRunTakesTheWeightsMomentumAndStepCount

Two runs of different seeds differ. After the carry the second holds the weights and momenta of
the first bit for bit and a step count of 1.

## AThawedSlotStartsFromZeroMomentum

The source run trains with the first layer frozen, so its optimizer keeps no momentum for it.
The rebuilt run trains every layer; after the carry its first layer's momenta are the zeros they
were made with, and its weights equal the source's.
