# tests/layers/train/test_pattern_group_assigner.cpp


Suites: `Small_PatternGroupAssigner`, `Small_PatternGroupRules`, `Small_PatternGroupSection`,
`Small_PatternGroupSectionRefusal`.

Tests `PatternGroupAssigner`, `check_group_rules` and `make_pattern_assigner` of
`pattern_group_assigner.hpp`. The model of the file has four parameters: `backbone.0.weight`,
`backbone.0.bias`, `head.weight` and `head.bias`. This file needs no device.

## scaled_rule, assign_model, RefusedRow

`scaled_rule` returns a rule over a pattern whose group has the given `lr_scale`. `assign_model`
builds an assigner over a list of rules and sorts the model. A `RefusedRow` holds an array the
factory refuses and the two things its message must name.

## AParameterTakesTheGroupOfItsRule

With the rule `backbone.*`, the two backbone parameters are in group 1 and the head stays in
`K_UNMATCHED_GROUP`.

## TheUnmatchedGroupComesFirstAndChangesNothing

The assignment holds two groups. Group 0 has an `lr_scale` of 1, no decay override and `decays`
true; group 1 has the rule's `lr_scale` of 0.125.

## TheFirstMatchingRuleWins

With the rules `*.bias` then `backbone.*`, `backbone.0.bias` is in group 1 and
`backbone.0.weight` in group 2: the indices are 2, 1, 0, 1.

## NoRuleLeavesEveryParameterUnmatched

An assigner over no rule gives one group and puts all four parameters in it.

## ARuleNoNameMatchesIsRefused

The rules `backbone.*` then `neck.*` return `InvalidDescription` naming "rule 1", `'neck.*'` and
"takes no parameter".

## ARuleAnEarlierRuleShadowsIsRefused

The rules `*` then `head.*` return `InvalidDescription` naming "rule 1", `'head.*'` and "an earlier
rule".

## AnEmptyPatternIsRefused

`PatternGroupAssigner::make` over a second rule with an empty pattern returns `InvalidDescription`
naming "Parameter group rule 1", `'match'` and "empty".

## AGroupTheCheckRefusesIsRefused

A rule whose group has an `lr_scale` of -2 returns `InvalidDescription` naming "Parameter group
rule 0" and `lr_scale`.

## TheAssignerHoldsItsRulesInOrder

`rules()` of an assigner built over `a.*` and `b.*` returns the two, in that order.

## AnArrayIsReadIntoItsRules

The array `[{"match": "backbone.*", "lr_scale": 0.125}, {"match": "head.bias", "decays": false}]`
sorts the model into the indices 1, 1, 0, 2; group 1 has the scale 0.125 and group 2 does not
decay.

## AStatedDecayOverridesAndAnAbsentOneDoesNot

A rule that states `"weight_decay": 0.25` gives a group with `override_decay` set and that decay. A
rule that states only `"lr_scale": 2` gives a group without the override.

## TheArrayIsRefused

Suite `Small_PatternGroupSectionRefusal`, nine rows, each `InvalidDescription`. An entry that is no
object, a value that is no array, an entry without `match`, a `match` that is no string, an unknown
key, an `lr_scale` that is no number and a `decays` that is no boolean are refused by the name of
the entry or member. A negative `lr_scale` and an empty `match` are refused as "Parameter group
rule 0".

## AStatedStartRateReachesTheGroupOfItsRule

A rule's `warmup_initial_lr` is read into its group and leaves the unmatched group at 0.

## RulesWithoutWarmupStartsKeepTheirOtherKeys

`without_warmup_starts` takes `warmup_initial_lr` out of a rule and leaves `lr_scale`.

## ASectionThatIsNoArrayKeepsItsMembers

An `llrd` object is returned with its members.
