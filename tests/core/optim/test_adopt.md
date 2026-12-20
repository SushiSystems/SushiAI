# tests/core/optim/test_adopt.cpp


Suites: `Small_AdoptOptions`, `Small_AdoptClipBound`, `Small_Adopt`.

Tests `Optim::Adopt` on the host backend over one float32 slot `weight` whose elements start at 1.
A case writes the gradient of each step and reads the parameter or a state tensor back. The
expected values are sums worked by hand from the algorithm of the ADOPT paper, written beside each
case; the five-step case compares against that algorithm run in double precision by
`reference_run` of the test, which shares no code with the kernel. Two updates are compared within
8 unit roundoffs of float32 and five within 64.

## Small_AdoptOptions, AnOptionOutsideItsRangeIsRefused

Five rows: `beta1` of 1 and of -0.1, `beta2` of 1 and of -0.1, `eps` of 0. `check_adopt_options`
returns `InvalidDescription` naming the option.

## Small_AdoptClipBound, TheBoundIsTheFourthRootOfTheUpdatesTaken

`adopt_clip_bound` of 1, 16 and 81 is 1, 2 and 3.

## TheFirstStepMovesNoParameter

With a rate of 0.1 and a weight decay of 0.5, one step over the gradients 0.5, -2 and 0 leaves
every element at exactly 1: the first step neither steps nor decays.

## TheFirstStepKeepsTheSquareOfTheGradient

After that step the first moment is 0 and the second moment is exactly 0.25, 4 and 0.

## TheStateIsTheTwoMomentsOfTheSlot

`run_state()` lists `weight.first_moment` and `weight.second_moment`, in that order.

## TheSecondStepDividesByTheRootOfTheMomentBeforeIt

Gradients 2 and 4, then 1 and -2. The second step divides by the roots 2 and 4 of the first
step's moment, so the normalised gradients are 0.5 and -0.5, the first moment a tenth of each,
and the parameters 0.995 and 1.005 at a rate of 0.1. An Adam, which divides by a moment that
already holds the current gradient, gives other values.

## TheNormalisedGradientIsHeldToTheBoundOfItsStep

Gradients 0.5, then 4 and -4. The quotient 8 is held to the bound 1 of the second step, so the
parameters are 0.99 and 1.01.

## ASecondMomentUnderTheFloorDividesByTheFloor

With `eps` 0.5, a first gradient of 0 leaves a moment of 0. The second gradient 0.25 is divided
by the floor 0.5, and the parameter is 0.995.

## TheSecondMomentKeepsOneMinusBeta2OfTheSquare

With `beta2` 0.75, gradients 2 then 4 leave a second moment of 0.75 * 4 + 0.25 * 16 = 7.

## TheDecayShrinksTheParameterFromTheSecondStepOn

Rate 0.1, weight decay 0.5, gradients 2 then 1: the parameter is 1 * 0.95 - 0.1 * 0.05 = 0.945.

## ASlotThatDoesNotDecayKeepsItsScale, DecayAllDecaysASlotThatDoesNotDecay

The same two steps over a slot whose `decays` is false end at 0.995, and at 0.945 again once
`decay_all` is set.

## FiveStepsEqualThePapersSpelling

Five steps over three elements with `beta2` 0.5 and a weight decay of 0.25. The gradients are
chosen so that the bound holds some quotients and not others on the later steps. The parameters
equal those of `reference_run` within 64 unit roundoffs.

## TheUpdateReplays

`is_replay_invariant()` is true: every scalar of the update is read at replay.
