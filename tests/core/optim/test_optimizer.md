# tests/core/optim/test_optimizer.cpp


Suites: `Small_ParameterDecay`, `Small_ParameterDecayKernel`, `Small_ParameterDecayType`,
`Small_OptimizerGroups`, `Small_OptimizerTransforms`, `Medium_SetLearningRate`,
`Medium_OptimizerTransformsFatal`.

Tests `ParameterSlot::decays`, the `decay_all` option and the `ParameterGroup`s of SGD and AdamW,
and the gradient transforms of `Optim::Optimizer`: `add_gradient_transform` and
`gradient_transforms`. The fixture runs on a `HostExecutionBackend` and makes two slots of three float32 elements, each
starting at 2 with a zero gradient: `weight`, which decays, and `bias`, which does not. Both
optimizers use the rate 0.5 and the weight decay 0.5, so a decayed parameter is 1.5 after one
step. Every factor is a power of two, so the values are compared exactly.

`Small_OptimizerGroups` has four rows, SGD and AdamW under the kernels `Fused` and `Separate`.
Its slots both decay: `weight` is in group 0, which changes nothing, and `bias` is in group 1,
the group each case states.

## ANegativeRateIsFatal

`Medium_SetLearningRate`, a death test: `set_learning_rate(-0.5)` on an SGD stops the process, and
the report names the rate and says it is negative or not finite. The refusal itself is tested
small on `check_learning_rate`; this case checks only that `set_learning_rate` stops on it.
The suite has its own fixture, which holds a host backend and one slot, so a child of the death run
builds nothing it does not use.

## SGDDecaysOnlyTheSlotsThatTakeIt

For the kernels `Fused` and `Separate`, one SGD step leaves the weight at 1.5 and the bias
at 2.

## AdamWDecaysOnlyTheSlotsThatTakeIt

For the kernels `Fused` and `Separate`, one AdamW step leaves the weight at 1.5 and the bias
at 2.

## SGDDecayAllDecaysEverySlot, AdamWDecayAllDecaysEverySlot

With `decay_all` true, one step of the optimizer leaves both parameters at 1.5.

## WithoutTheKeyDecayAllTheBiasIsLeftAlone, TheKeyDecayAllReachesTheOptimizer

For the types `sgd` and `adamw`, an optimizer from `make_optimizer` without the key `decay_all`
leaves the weight at 1.5 and the bias at 2 after one step. With `"decay_all": true` it leaves
both at 1.5.

## WithoutGroupsTheOptimizerHoldsOneThatChangesNothing

For the types `sgd` and `adamw`, an optimizer built without groups holds one group with an
`lr_scale` of 1, no decay override and `decays` true.

## AGroupScalesTheRateOfItsSlots

With an `lr_scale` of 0.5 on group 1, one step leaves the weight at 1.5 and the bias at 1.75,
which is 2 * (1 - 0.25 * 0.5).

## AGroupOverridesTheDecayOfItsSlots

With `override_decay` and a `weight_decay` of 0.125 on group 1, one step leaves the weight at 1.5
and the bias at 1.875, which is 2 * (1 - 0.5 * 0.125).

## ADecayThatDoesNotOverrideIsNotRead

A `weight_decay` of 0.125 without `override_decay` leaves the bias at 1.5, the optimizer's decay.

## AGroupThatDoesNotDecayLeavesItsSlots

With `decays` false on group 1, one step leaves the weight at 1.5 and the bias at 2.

## DecayAllDecaysASlotOfAGroupThatDoesNot

With `decays` false on group 1 and `decay_all` on the optimizer, one step leaves the bias at 1.5.

## ARateSetLaterIsScaledByTheGroup

With an `lr_scale` of 0.5 on group 1 and `set_learning_rate(0.25)` before the step, the weight is
1.75 and the bias 1.875, which is 2 * (1 - 0.125 * 0.5).

## AWarmupStartsItsSlotsAtTheirInitialRate

A group warming over 4 updates from 0.25 steps its first update at
`0.25 + (0.5 - 0.25) / 4 = 0.3125`, exact in float32, so its slot keeps `2 (1 - 0.3125 * 0.5)`.
The group beside it, which changes nothing, steps at 0.5.

## ADecayScaleMultipliesTheDecayOfItsSlots

A `decay_scale` of 2 decays the slot by `0.5 * 2`, so it keeps `2 (1 - 0.5)`.

## TheRateMomentumAndDecayOfEveryUpdateFollowTheHostTable

SGD with a group that warms over 4 updates, its rate from 0.25 to 0.5 and its momentum from 0 to
0.5, and a decay scale of 0.5, takes 6 updates of a gradient of ones. The weight equals the one a
host loop reaches from the table of rates and momenta, within 1e-5.

## AMomentumWarmupRampsTheMomentumOfSgd

SGD with momentum 0.5 over a warmup of 4 updates from momentum 0, the rate held at 0.5, and a
gradient of ones. The first step takes the gradient into the buffer; the second has a momentum of
`0.5 * 2 / 4 = 0.25`, so the buffer is 1.25 and the weight moves by `0.5 * (1 + 1.25)` in all.

## AMomentumWarmupOfSgdWithoutMomentumIsRefused

`make_optimizer` with a `warmup_momentum` and SGD's default momentum of 0 returns
`InvalidDescription` naming `'sgd'`: there is no momentum to ramp.

## ARefusedGroupRefusesTheOptimizer

A group 1 with an `lr_scale` of -1 makes the factory of the row return `InvalidDescription` naming
"Parameter group 1" and `lr_scale`.

## ASlotOfAGroupThatDoesNotExistIsRefused

For the types `sgd` and `adamw`, `make_optimizer` with two groups and a `bias` slot whose
`group_id` is 2 returns `InvalidDescription` naming `'bias'`, "group 2" and "2 group(s)".

## TheGroupsGivenToTheRegistryReachTheOptimizer

For the types `sgd` and `adamw`, `make_optimizer` with two groups, the second with an `lr_scale`
of 0.25, builds an optimizer whose `groups()` holds both.

## AnOptimizerStartsWithAnEmptyChain

`Small_OptimizerTransforms` builds an SGD of rate 0.5 with no decay over the two slots, whose
parameters start at 2. Its `gradient_transforms()` has size 0.

## TheTransformsRewriteTheGradientBeforeTheUpdate

The weight's gradient is 4, NaN, -4. With a `ZeroNonFinite` and then a `ClipByValue` of 2 added
through `add_gradient_transform`, the update reads 2, 0, -2 and one step leaves the weight at
1, 2, 3. The bias stays at 2 and the chain has size 2.

## ASeparateKernelTakesATransformThatRewritesTheGradient

On an SGD made with `UpdateKernel::Separate`, a `ZeroNonFinite` is accepted and one step over
the gradient 4, NaN, -4 leaves the weight at 0, 2, 4.

## AGlobalNormClipAddedAsATransformScalesTheUpdate

A `ClipByGlobalNorm` of 2.5 added through `add_gradient_transform` halves the gradient 3, 4, 0,
whose norm is 5: one step leaves the weight at 1.25, 1, 2. `gradient_clip()` stays null, since
only `enable_gradient_clip` hands the clip out.

## ASeparateKernelRefusesATransformThatScalesTheUpdate

On a `Separate` SGD the same clip fails with `InvalidDescription` and "UpdateKernel::Fused",
and the chain stays empty.

## ATransformBehindOneThatScalesTheUpdateIsRefused

After `enable_gradient_clip(1.0)`, adding a `ZeroNonFinite` fails with `InvalidDescription`,
"'clip_by_global_norm' scales the update" and "'zero_nans' cannot follow it"; the chain keeps
its one transform.

## ANullTransformIsRefused

`add_gradient_transform(nullptr)` fails with `InvalidDescription` and "no null gradient
transform".

## ATransformAddedToACompiledStepIsFatal, AClipEnabledOnACompiledStepIsFatal

`Medium_OptimizerTransformsFatal`, two death tests. The fixture records the SGD's update with
`record_into_step`, as a compiled step does. `add_gradient_transform` then stops the process
with "compiled step" and "it is added first", and `enable_gradient_clip` with "compiled step"
and "it is enabled first".
