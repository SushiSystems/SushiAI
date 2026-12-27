# tests/core/optim/test_adamw.cpp


Suites: `Small_AdamW`, `Small_AdamWKernel`, `Small_AdamWOptions`, `Small_AdamWMomentIndex`,
`Small_AdamWCaution`.

Tests what `check_adamw_options()` refuses, the state an `AdamW` starts from, its first update
and its two cautious options.

The optimizer is built on a `HostExecutionBackend`, which allocates the moments and replays the
update on the host, so the file is small. `test_optimizer.cpp` covers weight decay per slot,
`test_run_state.cpp` the names of the moments in a run state, and
`tests/layers/train/test_trainer/test_fused_optimizer.cpp` the fused kernel against the separate
operations.

## Small_AdamW

The fixture's `make_slots` returns one slot "weight" of three elements at 1.0, with the gradient
2.0, -3.0 and 0.5.

## TheReplayFollowsTheKernel

Rows over `UpdateKernel`: an AdamW reports itself replay invariant with the fused kernel and not
with `UpdateKernel::Separate`.

## TheCheckRefusesOptionsOutsideTheirRange

Rows over the options: a `beta1` of 1.0 and a `beta2` of -0.1 each fail with
`InvalidDescription` naming the option and "[0, 1)". An `eps` of 0 fails with "eps must be
positive". The separate kernel with `cautious`, and with `cautious_weight_decay`, fails naming
the option and "fused kernel".

## MakeRunsTheOptionsCheck

`make()` with a `beta1` of 1.0 fails with the same refusal as the check.

## TheMomentsStartAtZero

Both moments of the one parameter hold zeros after `make()`.

## TheFirstStepMovesEachElementByTheRate

With a rate of 0.1 and no decay, one step moves each element by 0.1 against the sign of its
gradient, within 1e-6. On the first step the bias-corrected moments are the gradient and its
square, so the update is the gradient over its own size plus `eps`.

## TheFirstStepFillsTheFirstMoment

After one step the first moment is 0.1 times the gradient, within 1e-6.

## AnIndexPastTheLastParameterIsRefusedWithBothCounts

`check_moment_index(1, 1)` refuses with InvalidDescription and names "updates 1 parameters" and
"no moment 1". `first_moment()` and `second_moment()` stop the process on that refusal; the
check is tested on values, so no child process runs.

## TheIndexOfTheLastParameterIsAccepted

`check_moment_index(0, 1)` succeeds.

## ACautiousDecaySparesAnElementTheStepMovesAwayFromZero

Rate 0.1, weight decay 0.5, `cautious_weight_decay`. The first direction of each element is the
sign of its gradient. Elements 0 and 2 step towards zero and decay: 1 * 0.95 - 0.1 = 0.85.
Element 1 steps away from zero and keeps its scale: 1 + 0.1 = 1.1, where the plain update gives
1.05.

## ACautiousStepSkipsAnElementWhoseMomentOpposesItsGradient

Rate 0.1, no decay, `cautious`. After the gradients 2, -3, 0.5 and then -0.5, -3, 0.5 the first
moments are 0.13, -0.57 and 0.095. Element 0's moment opposes its gradient, so it stays at 0.9.
The two others agree, a share of two thirds, and step by 1.5 times the plain 0.1: 1.25 and 0.75.
The second moments were chosen so that their corrected roots are 3 and 0.5.

## ACautiousUpdateReplays

An AdamW with `cautious` reports itself replay invariant.

## Small_AdamWCaution, FiveStepsEqualTheReferenceSpelling

Three rows: `cautious`, `cautious_weight_decay`, and both. Five steps from the parameters 1, -1,
0.5 and -2 at a rate of 0.1 and a decay of 0.5, over gradients in which every element changes
sign. The parameters equal those of `reference_run`, which applies the update in double precision
as the papers spell it and shares no code with the kernel, within five times the bound of one
update. No product the two masks test is nearer to zero than 0.018, so float32 and double take
the same branch.

## Small_AdamWCaution, FiveStepsDifferFromThePlainUpdate

The same five steps without either option end at other parameters, so a row whose option was
ignored fails.

## Small_AdamWCaution and Small_AdamWKernel, AFloat64SlotStepsWithinRoundoffsOfDouble

The same five steps over a float64 slot, once per cautious row and once per `UpdateKernel` without a
cautious option, end within 160 unit roundoffs of double of `reference_run`. The rate 0.1 and the
betas are not exact in float32, so a scalar rounded to float32 misses the bound.
