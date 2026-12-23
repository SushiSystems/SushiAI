# tests/applications/programs/source/test_phased_training.cpp


Suites: `Medium_PhasedTraining`.

Tests `train_phases` of `applications/programs/source/phased_training.hpp` over the tiny run's
linear, GELU, linear model with its first layer frozen until epoch 1 of 2. `prepare_run` builds
the step on the CPU SYCL device; each phase's training is a recording fake, so the file tests the
cuts and the rebuild and trains nothing.

## AThawCutsTheRunAndGivesTheThawedLayerItsSlots

The oracle is the model: 2 trainable tensors while the first linear layer is frozen, 4 once it
thaws. The run of two epochs is cut at epoch 1 into phases of one epoch each.

## ARunThatCannotRebuildRefusesAThawInsideIt

A cluster run gives `single_phase_only`; the refusal names the thaw epoch and no phase runs.
