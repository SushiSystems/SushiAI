# tests/core/optim/test_composite_optimizer.cpp


Suites: `Small_CompositeOptimizer`, `Small_CompositeFile`, `Medium_CompositeOptimizerFatal`.

Tests `Optim::CompositeOptimizer` and `Optim::make_composite` of `composite_optimizer.hpp` on the
host backend. The model has four float32 slots that start at ones: "body.weight" `[2, 3]`,
"body.bias" `[3]`, "head.weight" `[4, 2]` and "head.bias" `[2]`, nineteen elements in all. The
oracle of a composite is its parts run as optimizers of their own over a second model with the
same gradients; where a case names values, the parts are SGD without momentum, whose step is the
rate times the gradient.

## CompositeRun

Holds the host backend. `model` returns the four slots, `picked` a subset of them,
`write_gradients` and `fill_gradients` write a step's gradients, `values_of` reads every parameter.
`muon_over`, `adamw_over` and `sgd_over` build a part, `compose` a composite of two parts,
`two_rates` an SGD at 0.5 on the matrices with one at 0.25 on the vectors, and `from_file` the
composite a JSON text states through `make_optimizer`.

## MuonOnTheMatricesWithAdamWOnTheRestEqualsTheTwoRunApart

A composite of a Muon over the two matrices and an AdamW over the two vectors takes three steps.
A Muon and an AdamW of the same options take the same three steps over a second model. Every
parameter of the two models is equal, bit for bit, and differs from its start.

## ACompositeFromAFileEqualsTheTwoRunApart

The same comparison with the composite built from a file: a part with `min_rank` 2 and a `muon`
optimizer, then a part with no condition and an `adamw` optimizer. The composite holds four slots.

## TheTypeNameSpellsThePartsAndTheirSlots

`type_name()` opens with "composite(muon:2,adamw:2)@" and ends in sixteen lower-case hexadecimal
digits.

## TheTypeNameCountsThePartsItDoesNotSpell

A composite of forty SGD parts of one slot each spells sixteen of them, the 95 characters that fit
in the 96 a name gives its parts, and counts the rest: the name opens with
"composite(sgd:1,sgd:1,", continues with ",sgd:1,+24)@" and is 127 characters long, within
`K_COMPOSITE_NAME_LIMIT`. `single_slots` returns the forty slots and `one_part_each` the composite.

## ACompositeIsAPartLikeAnyOther

A composite of two SGD parts over the two matrices, at 0.5 and 0.25, is the first part of a
composite whose second is an SGD at 0.125 over the vectors. Its name opens with
"composite(composite:2,sgd:2)@". After two steps with gradients of ones "body.weight" is at 0,
"head.weight" at 0.5 and "head.bias" at 0.75, and the inner composite counts two steps.

## AnotherRoutingOfTheSameCountsIsAnotherOwner

Two composites of two SGD parts of two slots each, one split by layer and one by rank, have
different type names. Each accepts its own name as the owner of a run state;
`check_state_owner` of one with the name of the other fails with `Incompatible`.

## TheRunStateListsTheTensorsOfEveryPart

`run_state()` of the Muon and AdamW composite lists six tensors in part order, from
"body.weight.momentum" to "head.bias.second_moment", and one scalar, "step_count".

## ThePartsCountTheStepsOfTheWhole

After two steps, `step_count()` of the composite and of both parts is 2.

## TheRateIsAFactorOnTheRateOfEveryPart

`learning_rate()` of a new composite is 1. After `set_learning_rate(0.5)` and then
`set_learning_rate(0.25)` it is 0.25 and the parts hold 0.125 and 0.0625: the factor multiplies
the rate a part was made with, not the rate of the call before.

## AStepAppliesTheRateOfEachPartToItsSlots

With gradients of ones, one step leaves the matrices at 0.5 and the vectors at 0.75.

## TheClipOfTheWholeScalesTheUpdateOfEveryPart

With `enable_gradient_clip(2.0)` and gradients whose norm is 2 in each slot and 4 over the four,
one factor of 0.5 scales every update: an element whose gradient is 1 ends at 0.75 in a matrix,
one whose gradient is 2 ends at 0.75 in a vector, and one whose gradient is 0 stays at 1.

## AListedTransformRewritesTheGradientsOfEveryPart

A file that lists `clip_by_value` with the limit 0.5 beside its parts turns gradients of ones into
halves for both parts: a matrix ends at 0.75 and a vector at 0.875.

## AnOverflowInOnePartSkipsTheStepOfEveryPart

With a loss scaler on the composite and a NaN in the gradient of "body.bias", a step leaves all
nineteen elements at 1 and every step count at 0. The next step, with gradients of the scale the
scaler then holds, applies both parts' rates and counts as step 1.

## ACompositeReplaysWhenEveryPartDoes

A composite of two fused SGD parts is replay invariant. One whose second part records separate
operations is not, and `enable_gradient_clip` on it fails with `InvalidDescription`.

## APartWithAClipOfItsOwnIsRefused, APartThatHasSteppedIsRefused

`make` fails with `InvalidDescription` and "'sgd' part" for a part with a gradient clip ("clip of
its own") and for a part that has taken a step ("1 update(s) of its own").

## ASlotNoPartHoldsIsRefused, ASlotTwoPartsHoldIsRefused, APartWithASlotTheCompositeLacksIsRefused

`make` fails with `InvalidDescription` when "head.bias" is in no part ("'head.bias' is held by 0
parts"), when "body.bias" is in both ("'body.bias' is held by 2 parts"), and when the parts hold
four slots of which the composite was given three ("hold 4 parameters", "was given 3").

## APartOverAnotherTensorOfTheSameNameIsRefused

`make` fails with `InvalidDescription`, "'body.weight'" and "another tensor" when the part for the
matrices was built over the slots of a second model: the names are those of the composite and the
tensors are not.

## NoPartIsRefused, ANullPartIsRefused

`make` fails with `InvalidDescription` for an empty list of parts ("at least one part") and for a
null part ("no null part").

## TheStatedRateOfACompositeIsItsFactor

A file with `learning_rate` 0.5, a part that matches "body.*" at the rate 0.5 and a part for the
rest at 0.25 builds a composite whose `learning_rate()` is 0.5. With gradients of ones a step
leaves "body.bias" at 0.75 and "head.weight" at 0.875.

## AFileThatStatesNoCompositeIsRefused

Each row fails with `InvalidDescription` and names the place at fault.

| Row | The file | Refusal holds |
| --- | --- | --- |
| `NoPartsKey` | empty | "optimizer", "has no 'parts'" |
| `AnEmptyPartsList` | `parts` empty | "optimizer 'parts'", "lists no part" |
| `AnUnknownKeyOfTheComposite` | `momentum` beside `parts` | "optimizer", "does not accept 'momentum'" |
| `AnUnknownKeyOfAPart` | a part with `matches` | "optimizer 'parts' entry 0", "does not accept 'matches'" |
| `APartWithoutAnOptimizer` | a part with `match` alone | "optimizer 'parts' entry 0", "has no 'optimizer'" |
| `AnOptimizerWithoutAType` | an empty `optimizer` | "optimizer 'parts' entry 0 'optimizer'", "has no 'type'" |
| `AnUnknownTypeOfAPart` | `type` "adam" | "unknown optimizer type 'adam'", "'composite'" |
| `AParameterNoPartTakes` | one part matching "body.*" | "optimizer 'parts'", "no rule takes parameter 'head.weight'" |
| `APartThatTakesNoParameter` | a part for everything, then one for "head.*" | "optimizer 'parts'", "rule 1 takes no parameter" |
| `APartWithAClipOfItsOwn` | a part whose optimizer states `clip_norm` | "optimizer", "clip of its own" |
| `AMuonPartGivenAVector` | one `muon` part for everything | "'body.bias' is none", "'composite' optimizer" |
| `ARateThatIsNotPositive` | `learning_rate` 0 | "optimizer 'learning_rate'", "must be positive" |

## APartPastTheLastStopsTheProcess

`part(2)` of a composite of two parts stops the process with "2 part(s)" and "part 2".
