# tests/core/optim/test_sharpness_perturbation.cpp

Suite: `Small_SharpnessPerturbation`.

Tests `Optim::SharpnessPerturbation` of `sharpness_perturbation.hpp` on the host backend, over
slots with stated weights and gradients. The ascent is recorded into a `StepTasks` replay, as a
compiled step replays it. Values are compared within 32 unit roundoffs of float.

## AscentAddsRhoTimesTheNormalisedGradient

The gradients (3, 0) and (0, 4) have a global norm of 5, so a radius of 0.5 adds 0.3 to the first
weight of the first slot and 0.4 to the second weight of the second.

## AnAdaptiveAscentScalesByTheWeightMagnitude

With adaptive weights the norm is that of |theta| g over both slots, the square root of 12, and
each element moves by rho theta^2 g over it.

## ARestoreCopiesTheKeptWeightsBitForBit

`restore_now()` after an ascent leaves every weight with its bits of before.

## AnOverflowedGradientPerturbsNothing

An infinite gradient, as an fp16 overflow writes it, leaves the weights as they were, so the
second pass computes from theta and the update's screens skip the step.

## ARadiusOfZeroIsRefused

`check_sharpness_options()` names `rho` for a radius of 0.

## NoSlotIsRefused

`make()` over no slot fails with `InvalidDescription`.
