# tests/core/optim/test_gradient_transform_registry.cpp


Suites: `Small_GradientTransformTable`, `Small_GradientTransformType`,
`Small_GradientTransformRegistry`, `Small_GradientTransformChainOfSix`.

Tests `Optim::K_GRADIENT_TRANSFORM_REGISTRY`, `Optim::make_gradient_transform` and
`Optim::apply_gradient_keys`, the last through `Optim::make_optimizer` over an SGD. The fixture
extends `TransformTest::TransformRun` with three slots: a `[2, 4]` matrix with units along axis
0, a `[4, 2]` matrix with units along axis 1 and a vector of three elements.

## TheTableNamesTheSixTransformsSortedByType

The table holds `adaptive_grad_clip`, `centralize`, `clip_by_block_rms`, `clip_by_global_norm`,
`clip_by_value` and `zero_nans`, in that order.

## EachTypeBuildsTheTransformOfItsName

One row per type with the least keys that build it; the transform's `type_name` is the type.

## ATypeTheTableDoesNotHoldIsRefused

"trust_ratio" fails with `InvalidDescription`, "unknown gradient transform type 'trust_ratio'"
and the name of a type the build has.

## AChainOfTheSixEqualsItsHostReference

One row per element type, float32 and float64. An SGD of rate 0.5 is built from a training
file's keys with the six transforms in the order zero_nans, clip_by_value (8),
clip_by_block_rms (3), adaptive_grad_clip (0.5, eps 1e-3), centralize and clip_by_global_norm
(2). The first gradient holds a NaN and an infinity, and every stage changes at least one slot.

The expected parameters come from `reference_parameters`, which runs the double-precision
functions of `transform_run.hpp` in the same order and then subtracts the rate times the
global-norm factor times the gradient. Every stated number is exact in float32, so the two
sides start from the same values.

The tolerance is 64 unit roundoffs of the element type. About 32 rounded operations lie between
a gradient and its update: the norms over up to 19 elements, the divisions and products of the
three clips, the mean and the subtraction. The update is of order one, and the subtraction
from a parameter of up to 4 adds 4 roundoffs; 64 is the next power of two. A numpy float32 run
of the same arithmetic differs from the double one by under 4 roundoffs.

## TheListIsAddedInTheOrderItIsWritten

The chain of that optimizer names the six types in the order of the list, and
`gradient_clip` is null: only `clip_norm` hands out the clip.

## TheClipNormKeyIsTheChainsClipByGlobalNorm

`{"clip_norm": 2.0}` gives a chain of one transform named "clip_by_global_norm".
`gradient_clip` returns its clip with a norm of 2, and the transform's `update_scale` is the
address of that clip's `scale`.

## TheClipNormKeyEndsTheListedChain

`clip_norm` beside a list of zero_nans and centralize gives the chain zero_nans, centralize,
clip_by_global_norm.

## NeitherKeyLeavesTheChainEmpty

An SGD with neither key has an empty chain and no clip, and `apply_gradient_keys` over `{}`
is ok and leaves both so.

## AClipNormBesideAListedGlobalNormClipIsRefused

Both spellings together fail with `InvalidDescription`, "optimizer 'clip_norm'" and
"'clip_by_global_norm' cannot follow it".

## ATransformBehindTheGlobalNormClipIsRefused

zero_nans listed behind clip_by_global_norm fails with "optimizer 'gradient_transforms' entry
1", "the last gradient transform" and "'zero_nans' cannot follow it".

## AListItCannotReadIsRefused

An entry without "type" fails with "entry 0 has no 'type'"; a clip_by_value without "limit"
fails with "entry 1 has no 'limit'"; "trust_ratio" fails as an unknown type; and a list that
is the number 3 fails naming "optimizer 'gradient_transforms'".
