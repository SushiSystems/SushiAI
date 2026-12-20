# tests/core/optim/test_musgd.cpp


Suites: `Small_MuSGD`, `Small_MuSGDOptions`.

Tests `Optim::MuSGD` and `Optim::check_musgd_options` of `musgd.hpp` on the host backend, over a
slot "weight" of shape `[2, 3]` and a slot "bias" of shape `[3]`, both starting at ones. The
oracle is `ReferenceSlot`, the published rule in double on top of `muon_reference.hpp`. A
parameter is compared within 8192 unit roundoffs of float, the bound of a direction.

## ReferenceSlot

Holds a parameter, the momentum of the orthogonalised half and the buffer of the SGD half.
`step` moves the momentum by `m <- mu m + (1 - mu) g`, orthogonalises it or its look-ahead,
subtracts `rate * muon_weight` times the direction, then applies SGD with momentum at
`rate * sgd_weight`, whose decay reads the parameter the direction has moved. A slot that is no
matrix takes the SGD half alone, at `rate`.

## AnOptionOutsideItsRangeIsRefused

| Change to the defaults | Refusal holds |
| --- | --- |
| `momentum = 1` | "[0, 1)" |
| `momentum = 0`, with the default Nesterov | "positive momentum" |
| `muon_weight = 0` | "positive finite factor" |
| `sgd_weight = -1` | "at least 0" |

Each fails with `InvalidDescription`.

## TheDefaultOptionsAreAccepted

`check_musgd_options(MuSGDOptions{})` is ok.

## OnlyAMatrixSlotCountsAsAMatrix

`matrix_count()` is 1 for the two slots.

## TheUpdateReplays

`is_replay_invariant()` is true.

## TheRunStateNamesAMuonMomentumOnlyForAMatrix

The run state lists `weight.momentum`, `weight.muon_momentum` and `bias.momentum`, in that order.

## AVectorSlotTakesSGDWithNesterovMomentum

After two steps at a rate of 0.1, "bias" equals the oracle of a slot that is no matrix.

## AMatrixSlotAddsTheOrthogonalisedDirectionToSGD

After two steps at a rate of 0.1, a weight decay of 0.01 and weights of 0.25 and 0.75, "weight"
equals the oracle of a 2 by 3 matrix.

## WithoutNesterovBothHalvesStepByTheirMomentum

The same two steps with `nesterov = false` and the default weights equal the oracle.

## AGroupScalesBothHalvesOfItsSlot

With "weight" in a second group whose `lr_scale` is 0.5, one step equals the oracle at half the
rate.
