# tests/core/optim/test_muon.cpp


Suites: `Small_Muon`, `Small_MuonStep`, `Small_MuonScale`, `Small_MuonOptions`.

Tests `Optim::Muon`, `Optim::check_muon_options` and `Optim::muon_update_scale` of `muon.hpp` on
the host backend, over one slot "weight" that starts at ones. The oracle is `MuonTest::MuonSlot`
of `muon_reference.hpp`: the published rule in double, with the triples of Polar Express the
reference lists and its factor 1.01. The rate 0.125, the momentum 0.875 and the gradients of
`OptimTest::gradient_of`, multiples of 0.25, are exact in float32, so both element types read the
same step scalars.

A float64 parameter is compared within 1048576 unit roundoffs of double. A round sums terms below
48 over at most eight products, so it rounds within 512 roundoffs, and the rounds after it multiply
that by less than 1100 in all; a start within 4 roundoffs is multiplied by less than 6400, the
product of the slopes of eight rounds at zero. A direction is then within 600000 roundoffs and two
steps of at most a quarter of it within 300000.

## MuonRun

Holds the host backend. `weight` returns the slot, `step` writes the gradient of a step and steps
the optimizer, `parameter_of` reads the parameter back.

## rule_of

Returns the rule of the oracle for a set of options and a scale: Polar Express over the stated
rounds, the factor 1.01 on the start, and the float32 nearest `K_MUON_EPSILON`, which is the value
the normalising kernel reads for either element type.

## AMatrixStepsAlongItsOrthogonalisedMomentum

Two steps of a float64 matrix equal two steps of the oracle, and `step_count()` is 2.

| Row | Shape | Nesterov | Weight decay | Rounds | Scale |
| --- | --- | --- | --- | --- | --- |
| `WideWithNesterov` | `[2, 3]` | yes | 0 | 5 | 1 |
| `TallWithoutNesterov` | `[8, 2]` | no | 0 | 5 | 2 |
| `WithDecay` | `[2, 3]` | yes | 0.25 | 5 | 1 |
| `OneRound` | `[2, 3]` | yes | 0 | 1 | 1 |
| `EightRounds` | `[3, 3]` | yes | 0 | 8 | 1 |

The scale is `sqrt(max(1, rows / columns))`, the aspect rule. With a decay the parameter is first
multiplied by `1 - rate * decay`, 0.96875.

## AFloat32MatrixFollowsTheSameRule

Two steps of a float32 `[2, 3]` matrix with five rounds equal the oracle within 32768 unit
roundoffs of float: by the same count the rounds after a round multiply by less than 160 in all
and the five by less than 1000, so a direction is within 86000 roundoffs and two steps of an
eighth of it within 21500.

## TheRmsScaleStepsByAFifthOfTheRootOfTheLongerSide

One step of a `[2, 3]` matrix under `MuonScale::Rms` equals the oracle at the scale
`0.2 * sqrt(3)`, within one unit roundoff of float: the rate times the scale reaches the kernel
as a float32, and the step is below 0.05.

## TheNewtonSchulzRowRunsTheStaticRounds

With `orthogonalizer` set to `K_NEWTON_SCHULZ_TYPE`, two steps equal the oracle run over five
rounds of the static triple (3.4445, -4.7750, 2.0315) with no factor on the start.

## AGroupScalesTheRateOfItsSlot

A slot in a group whose `lr_scale` is 0.5 steps as the oracle does at half the rate.

## ASlotThatDoesNotDecayIsNotShrunk, DecayAllShrinksEverySlot

With a weight decay of 0.25, a slot whose `decays` is false steps as the oracle does without
decay. With `decay_all` it steps as the oracle does with the decay.

## ARuleGivesTheFactorOfItsFormula

| Row | Rule | Rows by columns | Factor |
| --- | --- | --- | --- |
| `AspectOfAWideMatrixIsOne` | aspect | 2 by 8 | 1 |
| `AspectOfATallMatrixIsTheRootOfItsRatio` | aspect | 8 by 2 | 2 |
| `RmsOfAWideMatrixReadsItsColumns` | rms | 2 by 8 | `0.2 * sqrt(8)` |
| `RmsOfATallMatrixReadsItsRows` | rms | 8 by 2 | `0.2 * sqrt(8)` |

## AnOptionOutsideItsRangeIsRefused

| Change to the defaults | Refusal holds |
| --- | --- |
| `momentum = 1` | "[0, 1)" |
| `momentum = 0`, with the default Nesterov | "positive momentum" |
| `weight_decay = -0.1` | "at least 0" |
| `rounds = 0` | "at least one round" |

Each fails with `InvalidDescription`.

## TheDefaultOptionsAreAccepted

`check_muon_options(MuonOptions{})` is ok.

## AnUnknownOrthogonalizerIsRefused

`Muon::make` with `orthogonalizer` "cubic" fails with `InvalidDescription` and "unknown
orthogonalizer 'cubic'".

## ASlotThatIsNoMatrixIsRefused

`Muon::make` over "weight" and a slot "bias" of shape `[3]` fails with `InvalidDescription`,
"'bias' is none" and "'composite' optimizer", the optimizer that gives the slot to another.

## TheRunStateNamesOneMomentumASlot

`run_state()` lists one tensor, "weight.momentum". `type_name()` is "muon" and
`is_replay_invariant()` is true.
