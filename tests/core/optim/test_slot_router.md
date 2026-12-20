# tests/core/optim/test_slot_router.cpp


Suites: `Small_SlotRouter`, `Small_SlotRule`, `Small_SlotRuleRefused`.

Tests `slot_router.hpp`: `takes_slot`, `slot_layer_rank`, `check_slot_rule`, `read_slot_rule` and
`route_slots`. The fixture allocates float32 slots on a `HostExecutionBackend`; no task runs.
`model_slots` gives four slots: `body.weight` of shape `[2, 3]`, `body.bias` of `[2]`,
`head.weight` of `[3, 2]` and `embed.weight` of `[4, 2]`.

## ARuleTakesTheSlotsItsConditionsHoldFor

One row per rule and slot. A rule with no condition takes a vector. The pattern `head.*` takes
`head.weight` and leaves `body.weight`. With the exclusions `*.bias` and `*embed*`,
`tok.embed.weight` is left and `body.weight` is taken. A least rank of 2 leaves a vector and takes
a `[2, 3]` tensor. A least rank of 4 takes a tensor of 12 elements whose stated layer shape is
`[2, 1, 3, 2]`, and a least rank of 2 leaves a `[2, 3]` tensor whose stated shape is `[6]`.

## TheLayerRankIsTheStatedOneOrTheTensors

`slot_layer_rank` is 2 for a `[2, 3]` slot with no stated shape and 4 for a 12-element slot that
states `[2, 1, 3, 2]`.

## AnEntryStatesItsRule

The entry `{"match": "body.*", "exclude": ["*.bias", "*norm*"], "min_rank": 2}` gives a rule with
that pattern, those two exclusions in order and the rank 2.

## AnEntryWithNoKeyTakesEverySlot

The entry `{}` gives the pattern `*`, no exclusion and the rank 0.

## AnEntryThatCannotBeARuleIsRefused

One row per entry, read as "part 3". Each fails with `InvalidDescription`, "part 3" and the key at
fault: a `match` that is a number, an empty `match`, an `exclude` that is a string, an excluded
entry that is a number ("entry 1"), an empty excluded pattern, a `min_rank` that is a string, and
a `min_rank` of -1 and of 99, both outside the ranks a shape can have.

## ARuleWithANegativeRankIsRefused

`check_slot_rule` over a rule built by hand with the rank -2 fails with `InvalidDescription`,
"part 1 'min_rank'", "at least 0" and "-2".

## EverySlotGoesToTheFirstRuleThatTakesIt

Under a first rule of rank 2 that excludes `embed.*` and `head.*`, and a second rule with no
condition, the four model slots go to rules 0, 1, 1 and 1.

## ASlotNoRuleTakesIsRefused

With the one rule `body.*`, routing fails with `InvalidDescription` and "no rule takes parameter
'head.weight'".

## ARuleThatTakesNoSlotIsRefused

With a rule of no condition first and the rule `head.*` second, routing fails with
`InvalidDescription` and "rule 1 takes no parameter".

## NoRuleIsRefused

Routing with an empty rule list fails with `InvalidDescription` and "at least one rule".
