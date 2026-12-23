# tests/core/optim/test_optimizer_registry.cpp


Suites: `Small_OptimizerRegistry`, `Small_OptimizerRegistryKeys`.

Tests the optimizer each row of the optimizer registry builds.

This file needs no device. The three cases of `Small_OptimizerRegistry` run once per row of
`K_OPTIMIZER_REGISTRY` on a `HostExecutionBackend`. `tests/core/data/test_dataset_registry.cpp` covers an unknown type and an
unknown key.

## OptimizerRegistryTest

Holds the host backend; `make_slots` returns one slot "weight" of two rows and three columns, a
matrix, which the `muon` row takes and every other row takes as well.

## Small_OptimizerRegistry

Gives `OptimizerRegistryTest` to each row of the registry.

## Small_OptimizerRegistryKeys

Gives `OptimizerRegistryTest` to the cases that read the keys of one type.

## attributes_from

`attributes_from` parses JSON text as the attributes of an optimizer.

## row_attributes

`row_attributes` returns the attributes a row is built from: the members a case states, and for
`composite` also `parts` with one `sgd` part, without which that row builds nothing.

## ARowBuildsAnOptimizerOfItsType

`make_optimizer` with the row's type and the attributes of `row_attributes` returns an optimizer
whose type name opens with that type and which holds the one slot. The name of a `composite`
continues with its parts; `test_composite_optimizer.cpp` covers the rest of it.

## TheStatedRateReachesTheOptimizer

The row's factory, given `"learning_rate": 0.25`, returns an optimizer whose learning rate is
0.25 exactly. For `composite` that is its factor on the rates of its parts.

## TheGradientTransformsKeyReachesTheOptimizer

The row's factory, given a `gradient_transforms` list of one `zero_nans` entry, returns an
optimizer whose chain holds one transform of that name. The list itself is tested in
`test_gradient_transform_registry.cpp`.

## TheCautiousKeysOfAnAdamWReachItsOptions, AnAdamWWithoutTheCautiousKeysIsPlain

`make_adamw` with `cautious` and `cautious_weight_decay` true returns an `AdamW` whose options
hold both. With no key it returns one that holds neither.

## TheKeysOfAnAdoptReachItsOptions

`make_adopt` with `beta1` 0.5, `beta2` 0.25, `eps` 0.0625, `weight_decay` 0.125 and `decay_all`
true returns an `Adopt` whose options hold those five values.

## AnAdoptRefusesAnUnknownKey

`make_adopt` with the key `momentum` fails with `InvalidDescription` and "momentum".

## TheKeysOfALambReachItsOptions

`make_lamb` with `beta1`, `beta2`, `eps`, `weight_decay`, `weight_norm_floor`,
`weight_norm_ceiling` and `decay_all` returns a `Lamb` whose options hold those values.

## ALambRefusesAnUnknownKey

`make_lamb` with the key `momentum` fails with `InvalidDescription` and "momentum".

## TheKeysOfTheScheduleFreeOptimizersReachTheirOptions

`make_schedule_free_adamw` with its five keys and `make_schedule_free_sgd` with `momentum` return
optimizers whose options hold those values.

## AScheduleFreeAdamWRefusesAnUnknownKey

`make_schedule_free_adamw` with the key `momentum` fails with `InvalidDescription` and "momentum".

## TheKeysOfALionReachItsOptions

`make_lion` with `beta1` 0.5, `beta2` 0.25, `weight_decay` 0.125 and `decay_all` true returns a
`Lion` whose options hold those four values.

## ALionRefusesAnUnknownKey

`make_lion` with the key `momentum` fails with `InvalidDescription` and "momentum".

## TheKeysOfAMuSGDReachItsOptions

`make_musgd` with `momentum` 0.5, `nesterov` false, `muon` 0.25, `sgd` 0.75 and `weight_decay`
0.125 returns a `MuSGD` whose options hold those five values.

## AMuSGDRefusesAnUnknownKey

`make_musgd` with the key `dampening` fails with `InvalidDescription` and "dampening".

## TheKeysOfAMuonReachItsOptions

`make_muon` with `momentum` 0.5, `nesterov` false, `weight_decay` 0.125, `decay_all` true,
`orthogonalizer` "newton_schulz", `ns_steps` 3 and `scale` "rms" returns a `Muon` whose options
hold those seven values.

## AMuonWithoutKeysRunsFiveRoundsOfPolarExpress

`make_muon` with no key returns a `Muon` whose options name `polar_express`, five rounds, the
aspect scale and the learning rate 0.02.

## AMuonRefusesAnUnknownKey

`make_muon` with the key `dampening` fails with `InvalidDescription` and "dampening".

## AMuonRefusesAnUnknownOrthogonalizer

`make_muon` with `orthogonalizer` "cubic" fails with `InvalidDescription`, "optimizer
'orthogonalizer'", "unknown orthogonalizer 'cubic'" and "'polar_express'", a row the build has.

## AMuonRefusesAnUnknownScale

`make_muon` with `scale` "unit" fails with `InvalidDescription`, "optimizer 'scale'", "unknown
Muon scale 'unit'" and both rows, "'aspect'" and "'rms'".

## AMuonRefusesNoRound

`make_muon` with `ns_steps` 0 fails with `InvalidDescription`, "optimizer 'ns_steps'" and
"must be positive".
