# tests/core/optim/test_gradient_clip.cpp


Suites: `Medium_GradientClip`, `Medium_GradientClipRow`, `Medium_GradientClipFatal`,
`Small_GradientClip`, `Small_GradientClipType`, `Small_GradientClipNorm`,
`Small_GradientClipCheck`.

Tests the gradient clip of `Optim::Optimizer`: `enable_gradient_clip`, `set_clip_norm`,
`Optim::check_clip_norm`, `Optim::check_clip_kernel`, the `clip_norm` key of
`Optim::make_optimizer` and the update a clipped step applies. The `Medium_GradientClip` cases
run on the engine of the program; the `Small_` ones decide on values of a
`HostExecutionBackend`. Each slot has a float32 parameter of zeros and a stated gradient, and
`make_sgd` returns an SGD of rate 1 with no momentum and no decay. A parameter is compared
within 32 unit roundoffs of float.

## ANormAboveTheThresholdScalesTheUpdate

With the gradient 3, 4, 0, 0 and a clip norm of 1, one step leaves the parameter at -0.6, -0.8,
0, 0. `gradient_clip()` is not null and its `applied_scale()` is 0.2.

## ANormBelowTheThresholdLeavesTheUpdate

With the same gradient and a clip norm of 10, one step leaves the parameter at -3, -4, 0, 0 and
`applied_scale()` is exactly 1.

## TheNormIsTakenOverEverySlot

With the gradients 3, 0 and 0, 4, 0 in two slots and a clip norm of 2.5, one step leaves the
parameters at -1.5, 0 and 0, -2, 0. `gradient_count()` is 2.

## AThresholdSetAtRunTimeIsTheNextUpdates

With the gradient 3, 4 and a clip norm of 5, the first step leaves -3, -4. After
`set_clip_norm(2.5)` the second step leaves -4.5, -6.

## ASetClipNormIsTheOneTheClipHolds

After `enable_gradient_clip(5.0)` and `set_clip_norm(2.5)`, `max_norm()` is 2.5.

## TheMomentumKernelReadsTheFactor

An SGD of rate 1 and momentum 0.5 with a clip norm of 1 leaves the parameter at -0.6, -0.8
after its first step.

## AdamWReadsTheSameFactor

An AdamW of default options over the gradient 3, 4 with a clip norm of 1 reports an
`applied_scale()` of 0.2 after one step.

## AClippedStepAppliesTheClipAndAnUnclippedOneDoesNot

Two rows over the gradient 3, 4: without a clip one step leaves -3, -4, and with a clip norm
of 1 it leaves -0.6, -0.8.

## TheCheckRefusesANormThatIsNotPositiveAndFinite, TheCheckAcceptsAPositiveFiniteNorm

`check_clip_norm` fails with `InvalidDescription` and "positive and finite" for 0, -1, infinity
and NaN, and is ok for 0.5.

## TheCheckRefusesAnUpdateThatDoesNotReplay

`check_clip_kernel(false)` fails with `InvalidDescription` and "UpdateKernel::Fused";
`check_clip_kernel(true)` is ok.

## ARefusedClipLeavesNoClip

`enable_gradient_clip(0.0)` fails with "positive and finite" and `gradient_clip()` stays null.

## TheClipIsTheChainsClipByGlobalNorm

After `enable_gradient_clip(5.0)` the optimizer's chain holds one transform named
"clip_by_global_norm", whose `update_scale` is the address of the clip's `scale`.

## ASecondClipIsRefusedAndTheFirstStays

A second `enable_gradient_clip(2.5)` fails with `InvalidDescription` and
"'clip_by_global_norm' cannot follow it". The clip keeps its norm of 5 and the chain its one
transform; `set_clip_norm` is how a norm changes.

## ASeparateKernelRefusesTheClip

On an SGD made with `UpdateKernel::Separate`, `enable_gradient_clip(1.0)` fails with a message
containing "UpdateKernel::Fused".

## ANormSetWithoutAClipIsFatal, ANormThatIsNotPositiveAndFiniteIsFatal

Size (RW-166): a death check runs in a child process and took more than the 0.1 s of a `small`
test on the debug build, so both are in `Medium_GradientClipFatal`.

`set_clip_norm(1.0)` on an optimizer without a clip stops the process with a report containing
"no gradient clip". After a clip is enabled, `set_clip_norm(0.0)` stops it with "clip norm" and
"positive and finite".

## TheKeyClipNormEnablesTheClip, WithoutTheKeyNoClipIsEnabled, AClipNormOfZeroIsRefused

For the types `sgd` and `adamw`, `make_optimizer` with `{"clip_norm": 0.5}` returns an
optimizer whose clip has the `max_norm()` 0.5, and with `{}` one whose `gradient_clip()` is
null. `{"clip_norm": 0}` fails with `InvalidDescription`, "optimizer 'clip_norm'" and "positive
and finite".
