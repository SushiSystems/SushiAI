# tests/core/graph/test_host_evaluator.cpp


Suites: `Small_HostEvaluator`, `Small_HostEvaluatorProduct`, `Small_HostEvaluatorBinary`,
`Small_HostEvaluatorUnary`, `Small_HostEvaluatorNll`, `Small_HostEvaluatorBroadcast`,
`Small_HostEvaluatorSumAlong`, `Small_HostEvaluatorTranspose`, `Small_HostEvaluatorCoverage`.

Tests `Graph::HostEvaluator` and `Graph::host_evaluates` in
`modules/core/graph/include/SushiAI/graph/host_evaluator.hpp`. Every case builds a small graph
with a real `Graph::GraphBuilder`, writes its leaves, runs the evaluator and reads a result. No
case needs a device. Results made of small integers are compared exactly; a result that goes
through `exp`, `log`, `tanh` or `sqrt` is compared with its specified value through
`TestSupport::measure_relative_error` over `K_TRANSCENDENTAL_OPERATIONS`, eight rounded
operations.

## AProductMatchesItsHandValues

One row per storage of A = [[1, 2, 3], [4, 5, 6]] and B = [[1, 0], [0, 1], [1, 1]]: plain, A
stored transposed, B stored transposed, and a batch of two whose second B is zero. The product
is [[4, 5], [10, 11]], followed by four zeros for the batch.

## ABinaryRuleCombinesEachPair

One row per ADD, SUB, MUL, MAXIMUM and LESS_EQUAL over a = {1, 4, -2} and b = {3, 4, 5}: {4, 8, 3},
{-2, 0, -7}, {3, 16, -10}, {3, 4, 5} and {1, 1, 1}.

## AUnaryRuleMapsEachElement

One row per SCALE by -0.5, EXP, GELU, SILU, MISH, RELU, LEAKY_RELU of slope 0.25, ABS and SOFTPLUS over {1, -2}. The expected
values are e and 0.1353352832366127 for EXP, 0.8411919906082768 and -0.04540230591222494 for the
tanh form of GELU, and 0.7310585786300049 and -0.2384058440442351 for SILU, v / (1 + exp(-v)),
0.8650983882673103 and -0.2525014826957088 for MISH, v tanh(log(1 + exp(v))).
RELU gives {1, 0}, LEAKY_RELU {1, -0.5} and ABS {1, 2}. SOFTPLUS, log(1 + exp(v)), gives 1.3132616875182228 and
0.1269280110429725.

## TheLossIsTheMeanNegativeLogLikelihood

One row per NLL_LOSS case, each compared exactly: the one-hot rows {0, 1} and {1, 0} over the
log-probabilities {-1, -2} and {-3, -4} pick -2 and -3, so the loss is 5 / 2; the soft row
{0.25, 0.75} over {-1, -3} gives 0.25 + 2.25 = 2.5; three one-hot rows over {-1, -2}, {-3, -4}
and {-5, -6} pick -2, -4 and -6, so the loss is 12 / 3 = 4.

## HostEvaluatesNamesTheRuledOperations

`host_evaluates` is true for LEAF, MATMUL, NLL_LOSS, LAYER_NORM, SILU, MISH, RELU, ABS, SOFTPLUS, IM2COL,
DEPTHWISE_CONV2D, BATCHNORM2D, BATCHNORM_FOLD, SCATTER_ADD_ROWS, CAUSAL_MASK, DIV, MAXIMUM, SQRT,
LOG, POW, BROADCAST_ADD, BROADCAST_SUB, BROADCAST_MUL, BROADCAST_DIV, SUM_ALONG, TAKE_ALONG,
PUT_ALONG, ARGMAX_ROWS and TRANSPOSE, and false for ATAN.

## ATransposePlacesEachElementByItsPermutation

One row per permutation, each over an operand that holds 0, 1, 2 ... in order and compared
exactly. An operand of [2, 2, 3] with the swap (1, 0) turns each sample [[0, 1, 2], [3, 4, 5]]
into [[0, 3], [1, 4], [2, 5]], and the second sample the same way from 6. An operand of
[1, 2, 3, 2] holds 6a + 2b + c at (a, b, c); the cycle (1, 2, 0) writes 6 i2 + 2 i0 + i1 at
(i0, i1, i2), which is {0, 6, 1, 7, 2, 8, 3, 9, 4, 10, 5, 11}. The identity (0, 1) over
[1, 2, 2] returns {0, 1, 2, 3}.

## ADivisionDividesEachPair

{6, -9, 1} over {3, 3, 4} gives {2, -3, 0.25}, each quotient exact in binary.

## ASquareRootMapsEachElement

{4, 2.25} gives {2, 1.5}, within the transcendental bound.

## ALogarithmMapsEachElement

{2, 8} gives {ln 2, 3 ln 2} = {0.6931471805599453, 2.0794415416798357}, within the transcendental
bound.

## APowerRaisesEachElementToItsExponent

The exponent 3 over {2, -3} gives {8, -27}, within the transcendental bound.

## ABroadcastMeetsEachElementWithItsVectorElement

One row per ADD, SUB, MUL and DIV on each side over x = {1, ..., 6} of shape [2, 3]. A trailing
vector of three meets x[r, c] at c, a leading one of two at r. ADD with {10, 20, 30} gives
{11, 22, 33, 14, 25, 36}, and with {10, 20} gives {11, 12, 13, 24, 25, 26}. SUB of {1, 2, 3} gives
{0, 0, 0, 3, 3, 3}, and of {1, 2} gives {0, 1, 2, 2, 3, 4}. MUL by {1, 2, 3} gives
{1, 4, 9, 4, 10, 18}, and by {2, 3} gives {2, 4, 6, 12, 15, 18}. DIV by {1, 2, 4} gives
{1, 1, 0.75, 4, 2.5, 1.5}, and by {1, 2} gives {1, 2, 3, 2, 2.5, 3}.

## ASumAddsEveryElementOfEachKeptPosition

Over the elements 1, 2, ... in order: [2, 3] keeping [3] trailing gives {5, 7, 9}, keeping [2]
leading gives {6, 15}. [2, 2, 2] keeping [2] leading gives {10, 26}, keeping [2] trailing gives
{16, 20} (the odd and the even elements), and keeping [2, 2] trailing gives {6, 8, 10, 12}.

## ATakeReadsEachRowAtItsIndex

The [4, 3] table 1 to 12 with the INT64 index {2, -1, 1, 3} gives {3, 0, 8, 0}: -1 and 3 lie
outside [0, 3) and read as zero.

## APutWritesEachValueAtItsIndex

The picked values {5, 6, 7, 8} with the INT64 index {2, -1, 0, 3} into three columns give a [4, 3]
result with 5 at (0, 2) and 7 at (2, 0) and zero elsewhere: -1 and 3 are skipped.

## AnArgmaxGivesTheLowestColumnOfTheLargestElement

The rows {1, 5, 5}, {9, 2, 3} and {-1, -1, -1} give {1, 0, 0}: a tie keeps the lowest column.

## AReshapeKeepsTheElementsInOrder

A [2, 3] value reshaped to [3, 2] reads back as {1, 2, 3, 4, 5, 6}.

## ABiasReachesEveryRow

{10, 20, 30} added to [[1, 2, 3], [4, 5, 6]] gives [[11, 22, 33], [14, 25, 36]].

## TheColumnSumsAddEveryRow

SUM_ROWS of [[1, 2, 3], [4, 5, 6]] is {5, 7, 9}.

## ASelectionFollowsItsCondition

The condition {1, 0, 1} over {1, 2, 3} and {7, 8, 9} gives {1, 8, 3}.

## ACastToFloat32RoundsToFloat

A float64 {0.1, 0.5} cast to float32 reads back as {0.1f, 0.5}.

## AConstantFillsEveryElement

A CONSTANT of -1.5 over [2], which reads no leaf, holds {-1.5, -1.5} after `run()`.

## ALogSoftmaxNormalisesEachRow

The row {0, ln 3} becomes {ln 1/4, ln 3/4}.

## ALayerNormSavesItsStatisticsAndNormalisesTheRow

The row {1, 3} with epsilon 0.25, gain {2, 1} and bias {0, 1} saves the mean 2 and the inverse
deviation 1 / sqrt(1.25), and is written as {-2 / sqrt(1.25), 1 / sqrt(1.25) + 1}.

## AGatherCopiesTheNamedRows

The indices {2, 0} over the table [[1, 2], [3, 4], [5, 6]] give {5, 6, 1, 2}.

## AGatherPastTheTableIsRefused

The index 3 over a table of three rows makes `run()` fail with `InvalidDescription`, naming
"row 3" and "3 rows".

## AScatterAddsEachRowToTheRowItsIndexNames

The rows [[1, 2], [3, 4], [5, 6]] with the indices {2, 0, 2} into a result of three rows give
[[3, 4], [0, 0], [6, 8]]: row 0 takes [3, 4], row 1 stays zero and row 2 takes [1, 2] + [5, 6].

## AScatterPastTheResultIsRefused

The index 3 into a result of three rows makes `run()` fail with `InvalidDescription`, naming
"row 3" and "3 rows".

## ACausalMaskFillsTheEntriesAboveTheDiagonal

Two 3 by 3 matrices holding 1 to 9 and 11 to 19, with the fill -9, keep their diagonal and the
entries below it and have the entries (0, 1), (0, 2) and (1, 2) replaced by -9.

## AChannelSliceKeepsItsRange

Channels 1 and 2 of a [1, 1, 2, 3] value {1, ..., 6} are {2, 3, 5, 6}.

## AConcatJoinsTheLastAxis

{2, 3, 5, 6} of two channels joined with {1, 4} of one channel give {2, 3, 1, 5, 6, 4}.

## AChannelAffineAppliesThePairOfEachChannel

Gain {10, -1} and shift {0, 100} over {2, 3, 5, 6} of two channels give {20, 97, 50, 94}.

## AMaxPoolKeepsTheFirstMaximumOfEachWindow

Windows of two over {3, 3, 2, 7} give the maxima {3, 7} and the flat indices {0, 3}: of two equal
values the first is kept.

## AnUpsampleRepeatsEachPixel

{3, 7} upsampled by 1 by 2 gives {3, 3, 7, 7}.

## AConvolutionSumsEachWindowOverItsFilter

A 2 by 2 `conv2d` over x = 1..9 as a 3 by 3 image, with filters {1, 1, 1, 1} and {1, 0, 0, -1}
and biases {10, 0}, gives {22, -4, 26, -4, 34, -4, 38, -4}: the window sums 12, 16, 24 and 28
plus 10, and -4 for the second filter in every window. A CONV2D has no node of its own; the
builder emits IM2COL, MATMUL, BIAS_ADD and RESHAPE, and the new rule is IM2COL's.

## APaddedConvolutionReadsZeroOutsideTheImage

A 3 by 3 window padded by one over {1, 2, 3, 4} as 2 by 2, with the taps 1..9 and a zero bias,
gives {77, 67, 47, 37}. The first is 1*5 + 2*6 + 3*8 + 4*9.

## ADepthwiseConvolutionFiltersEachChannelByItsOwnTaps

A 2 by 2 depthwise window over two channels, the first 1..9 and the second ten times that,
with taps {1, 1, 1, 1} on the first and {1, 0, 0, -1} on the second, gives
{12, -40, 16, -40, 24, -40, 28, -40}.

## ABatchNormSavesItsStatisticsAndNormalisesEachChannel

Over [1, 2, 2, 2] with channel 0 = {1, 3, 5, 7} and channel 1 = {2, 2, 2, 2}, epsilon 4, gamma
{2, 1} and beta {0, 1}: the means are {4, 2}, the biased variances {5, 0} (exact), the inverse
deviations {1/3, 1/2}, and the result {-2, 1, -2/3, 1, 2/3, 1, 2, 1}.

## AFoldGivesTheScaleAndShiftOfEachChannel

With epsilon 4, gamma {2, 1}, beta {1, 0}, mean {4, 2} and variance {5, 0}, the scale is
{2/3, 1/2} and the shift {-5/3, -1}.

## AnOperationWithoutARuleIsUnsupported

A graph with an ATAN makes `run()` fail with `Unsupported`, naming "no rule" and the operation.

## ALeafLeftUnwrittenIsRefused

`run()` over a leaf "x" that was never written fails with `InvalidDescription`, naming "'x'" and
"write it".

## AReadBeforeRunIsRefused

`read()` of a computed value before `run()` fails with `InvalidDescription` and "no elements".

## AWriteOfAnotherCountIsRefused

Three elements written to a leaf of two fail with `InvalidDescription`, naming "needs 2
elements" and "got 3".

## AWriteOfAComputedValueIsRefused

Writing the result of an EXP fails with `InvalidDescription`, naming the operation and
"computes it".
