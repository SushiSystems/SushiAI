# tests/core/optim/test_orthogonalizer.cpp


Suites: `Small_Orthogonalizer`, `Small_PolarExpressRound`, `Small_PolarExpressConvergence`.

Tests `orthogonalizer.hpp`: `K_ORTHOGONALIZER_REGISTRY`, `newton_schulz_round`,
`polar_express_round` and `make_orthogonalizer_schedule`. Every case is host arithmetic and needs
no device. The oracle of a triple is `MuonTest::polar_express` of `muon_reference.hpp`, which
holds its own copy of the seven published triples and divides each by 1.01, 1.01 cubed and 1.01
to the fifth, as the reference implementation does.

## TheTableHoldsTheTwoSchedules

The table has two rows, `newton_schulz` then `polar_express`.

## TheStaticRowRepeatsItsCoefficients

Round 40 of the static row is exactly (3.4445, -4.7750, 2.0315).

## ARoundIsTheReferenceTripleOverItsSafetyFactors

One row per round 0, 1, 4, 6, 7 and 19. `polar_express_round` equals the oracle's triple of that
round; in round 0 the oracle's triple is divided once more by 1.01, its cube and its fifth power,
because the row folds the factor the reference puts on the norm into the first round. Rounds 7
and 19 are (1.875, -1.25, 0.375). The tolerance is 256 unit roundoffs of double: a coefficient is
below 24 in magnitude, and dividing by a product of the factor or by its power differs by fewer
than eight of its roundoffs.

## EightRoundsMoveASingularValueToOne

One row per singular value 0.001, 0.01, 0.1, 0.5 and 1. The helper `moved` applies the scalar
polynomial of each of the eight rounds of `make_orthogonalizer_schedule("polar_express", 8)`, and
the result is within 1e-12 of 1. The oracle is the published property of the composition, that it
maps the interval from 0.001 to 1 onto 1; the bound leaves room for the roundoffs of eight
polynomials in double.

## AScheduleListsItsRoundsInOrder

A schedule of three rounds has three triples, and its entries are those of rounds 0, 1 and 2.

## AnUnknownTypeIsRefused

The type "cubic" fails with `InvalidDescription`, "unknown orthogonalizer 'cubic'" and both row
names.

## NoRoundIsRefused

Zero rounds of `newton_schulz` fail with `InvalidDescription`, "'newton_schulz'" and "at least one
round".
