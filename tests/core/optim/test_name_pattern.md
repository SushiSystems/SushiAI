# tests/core/optim/test_name_pattern.cpp


Suites: `Small_NamePattern`, `Small_NamePatternList`, `Small_NamePatternCheck`.

Tests `matches_name_pattern`, `matches_any_pattern` and `check_name_pattern` of `name_pattern.hpp`,
the match the group assigners and the composite optimizer sort parameter names with. This file needs no device.

## MatchRow

A `MatchRow` holds a pattern, a parameter name and whether the name matches.

## TheWholeNameIsMatched

Suite `Small_NamePattern`, thirteen rows. An exact name matches itself and is no prefix of a longer
name. `backbone.*` matches `backbone.0.weight` and not `backbone2.weight`; `*.bias` matches
`layers.3.bias` and not `layers.3.weight`; `layers.*.weight` matches `layers.3.proj.weight`. A
wildcard takes an empty run (`layers*` matches `layers`), two wildcards backtrack (`*.a.*.b` matches
`x.a.y.a.z.b`), and `*` matches every name, the empty one included. An empty pattern does not match
`weight`, and `Head.*` does not match `head.weight`.

## ANameThatMatchesOnePatternMatchesTheList

`encoder.position` matches the list `embed.*`, `*.position` through its second pattern.

## ANameThatMatchesNoPatternDoesNotMatchTheList

`layers.0.weight` does not match the list `embed.*`, `*.position`.

## NoNameMatchesAnEmptyList

`weight` does not match an empty list of patterns.

## AnEmptyPatternIsRefused

`check_name_pattern("", "rule 2")` returns `InvalidDescription` naming "rule 2 is empty" and the
wildcard `'*'`.

## APatternOfOneCharacterIsAccepted

`check_name_pattern("*", "rule 2")` succeeds.
