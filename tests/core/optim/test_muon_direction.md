# tests/core/optim/test_muon_direction.cpp


Suites: `Small_MuonDirection`, `Small_MuonMatrixExtents`.

Tests `Optim::muon_matrix_extents` and `Optim::MuonDirection` of `muon_direction.hpp` on the host
backend, with a momentum coefficient of 0.9 and a rate of 0.1. The oracle of a direction is
`muon_reference.hpp`: the momentum blended in double, divided by its Euclidean norm plus
`K_MUON_EPSILON`, then `MuonTest::orthogonalised`. A momentum is compared within 8 unit roundoffs
of float and a direction within 8192, twice the bound of the iteration alone.

## MuonDirectionTest

Holds the host backend. `make_slot` returns a slot "weight" whose parameter holds ones;
`make_direction` makes its direction and runs `record_reset`; `make_scalars` writes one tuple with
`write_scalars`; `step` writes a gradient, records `record` and, when asked, `record_apply`, runs
them and returns the task count; `make_scalar` returns a one-element tensor.

## TheExtentsFollowTheLayerShape

| Slot | Result |
| --- | --- |
| `[6]` | none |
| `[1, 6]`, `[6, 1]` | none |
| `[2, 8]` | 2 by 8, scale 1 |
| `[8, 2]` | 8 by 2, scale 2 |
| `[2, 3, 1, 2]` | 2 by 6, scale `sqrt(3)` |
| `[2, 1, 3, 2]` | 2 by 6, scale 1 |
| `[2, 2, 6]` | 2 by 12, scale `sqrt(3)` |
| a tensor `[12]` whose `original_shape` is `[3, 4]` | 3 by 4, scale 1 |

## ASlotThatIsNoMatrixIsRefused

`make` over a slot of shape `[6]` fails with `InvalidDescription`, `'weight'` and "is none".

## AStatedShapeOfAnotherSizeIsRefused

`make` over a tensor of 6 elements whose `original_shape` is `[2, 4]` fails with
`InvalidDescription`, "8 elements" and "holds 6".

## AnIntegerParameterIsRefused

`make` over an int32 slot of shape `[2, 3]` fails with `InvalidDescription` and
"float32 or float64 parameter".

## TheMomentumKeepsOneMinusBetaOfTheFirstGradient

After one step the momentum is 0.1 times the gradient.

## TheDirectionOrthogonalisesTheLookAhead

After two steps with two gradients and Nesterov on, `direction()` is the oracle of
`0.9 m + 0.1 g`, where `m` is the momentum after the second step and `g` its gradient.

## WithoutNesterovTheDirectionOrthogonalisesTheMomentum

After the same two steps with Nesterov off, `direction()` is the oracle of `m`.

## AClipFactorScalesTheGradientTheMomentumTakes

With a clip tensor that holds 0.5, the momentum after one step is 0.05 times the gradient.

## AnOverflowedStepLeavesTheMomentum

With an overflow tensor that holds 1, the momentum is zero after one step.

## AnOverflowedStepLeavesTheParameter

With the same overflow tensor and `record_apply` recorded, the parameter still holds ones.

## TheApplyingTaskSubtractsTheScaledDirection

For a slot of shape `[4, 2]`, whose scale is `sqrt(2)`, one step with `record_apply` leaves
`1 - 0.1 * sqrt(2) * d`, where `d` is the oracle of the gradient.

## TheDirectionReportsThreeTasksBeforeItsIteration

`record` returns 28: three tasks and the 25 of the iteration.

## TheApplyingTaskDecaysTheParameterFirst

With `MuonStep::decay_factor` at 0.75, one step over the `[4, 2]` slot leaves
`0.75 - 0.1 * sqrt(2) * d`: the parameter is multiplied before the direction is subtracted.

## AStatedScheduleAndScaleReplaceTheDefaults

A float64 slot of shape `[2, 3]` is made with `MuonDirectionOptions` that state two rounds, the
first two triples of `MuonTest::polar_express`, and the scale 3. After one step without Nesterov
and with `record_apply`, the parameter is `1 - 0.1 * 3 * d`, where `d` is `MuonTest::iterated`
over the normalised gradient with the same two triples. The tolerance is four unit roundoffs of
float: the rate reaches the kernel as a float32, so a step of at most 0.3 carries less than one,
and the rounds add roundoffs of double only. `scale()` is 3, `task_count()` is 14, three tasks
and the 11 of two rounds, and the step recorded 15 with the applying task.

## AScaleThatIsNotPositiveIsRefused

`make` with a stated scale of 0 fails with `InvalidDescription`, "'weight'" and "positive finite
factor".
