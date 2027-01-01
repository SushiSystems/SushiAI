# tests/core/graph/test_builder.cpp


Suites: `Small_BatchedMatmul`, `Small_BatchedMatmulFlags` and `Small_BatchedMatmulRankRefusal`.

Tests the shapes and flags that `GraphBuilder::matmul` yields for rank-2 and rank-3 operands and
the shape `GraphBuilder::softmax` yields over the last axis. Every refusal case also expects the
graph's node count to be what it was before the refused calls.

The cases that differ only in data are parameterised suites: each row of a table runs the same
test, and the row's label is the suffix of the test name. `row_name` reads that label from a
row, and `operation_name` derives it from an operation's name. `ShapeRow`, `ShapePairRow` and
`DTypeRow` hold a label with one shape, two shapes or one element type.

## Rank2ProductKeepsItsShapeAndFlags

`matmul` over [3, 4] and [5, 4] with the second operand transposed yields [3, 5]. The node's
operation is `Ops::K_MATMUL`, its flag 0 is false and its flag 1 is true.

## EachFlagPairYieldsABatchedProduct

Runs once for each of the four transpose pairs of `Small_BatchedMatmulFlags`, with operands
shaped to fit it. A rank-3 product yields [2, 3, 5]. The node is a MATMUL that reads the two
operands in order, writes one value and carries the two flags it was given.

## BatchedProductTakesTheSharedBatchCount

`matmul` over [7, 2, 3] and [7, 3, 6] yields [7, 2, 6] with the first operand's layout and the
element type `Float32`.

## RefusesMixedRanksAndRanksOutsideTwoAndThree

Runs once for each row of `Small_BatchedMatmulRankRefusal`: a rank-2 operand with a rank-3 one
in either order, a rank-1 operand with a rank-3 one, and two rank-4 operands. `matmul` fails
with `InvalidDescription` and the node count does not change.

## RefusesUnequalBatchesAndInnerExtents

Against a [2, 3, 4] operand, `matmul` fails with `InvalidDescription` for a [3, 4, 5] operand, whose batch
differs, and for a [2, 5, 3] operand, whose inner extent differs.

## SoftmaxOverRank2KeepsItsRowsAndLastAxis

`softmax` over a [4, 5] input yields a value of the shape [4, 5].

## SoftmaxOverRank3KeepsItsShape

`softmax` over a [2, 3, 3] input yields a value of the shape [2, 3, 3].

## SoftmaxRefusesRankBelowTwo

`softmax` over a [5] input fails with `InvalidDescription` and adds no node.

Suites: `Small_CausalMaskOps` and `Small_CausalMaskRefusal`.

Tests `GraphBuilder::causal_mask`: the node it emits, the shapes it accepts and the operands it
refuses. Every case uses the fill -1e9.

## TheMaskWritesItsIdentity

Over [2, 5, 5] float64 scores the call is ok and emits one CAUSAL_MASK node that reads the
scores, writes the returned value and holds the fill in attribute slot 0. The graph has no
refusal.

## TheMaskKeepsShapeDTypeAndLifetime

Over [2, 5, 5] float64 scores the result has the shape [2, 5, 5], the type float64 and the
lifetime `Activation`.

## TheMaskAcceptsAnyNumberOfLeadingAxes

A [3, 3] matrix and a [2, 4, 3, 3] value both return a value of their own shape.

## TheMaskRefusesOperandsThatDoNotFit

Runs once for each row of `Small_CausalMaskRefusal`. Four rows fail with `InvalidDescription`:
a [5] vector ("[..., T, T] scores"), a [2, 4, 5] value ("[2, 4, 5]"), int32 scores ("half,
float32 or float64 scores") and a fill of minus infinity ("finite fill"). After each the node
count is unchanged and `has_refusal()` is true.

Suites: `Small_DepthwiseOps`, `Small_DepthwiseGeometrySlot`, `Small_DepthwiseTapsRefusal`,
`Small_DepthwiseGridRefusal` and `Small_DepthwiseWeightRefusal`.

Tests the three depthwise emitters of `GraphBuilder`: `depthwise_conv2d`,
`depthwise_conv2d_backward_input` and `depthwise_conv2d_backward_weight`. Most cases share one
geometry, a 3x3 window with unit stride and one pixel of padding, over a [2, 5, 5, 3] input and
[3, 3, 3] taps.

## DepthwiseConv2dWritesItsIdentityOverInputAndTapsInOrder

The result's producer is one `Ops::K_DEPTHWISE_CONV2D` node that reads the input and then the
taps and writes that one value.

## DepthwiseConv2dYieldsTheWindowGridOverThePaddedInput

The shared geometry yields [2, 5, 5, 3]. The same window with stride 2 on both axes yields
[2, 3, 3, 3].

## DepthwiseConv2dKeepsLayoutDTypeAndLifetime

Over a `Float64` input and `Float64` taps the result is tagged NHWC, has the element type
`Float64` and the lifetime `Activation`.

## DepthwiseConv2dStoresItsGeometryInTheGeometrySlots

Runs once for each of the eight slots of `Small_DepthwiseGeometrySlot`. For a 3x5 window with
padding 1 on top and 2 on the left over a [2, 7, 9, 3] input, the node's first eight
attribute values are 3, 5, 1, 1, 1, 1, 1 and 2: kernel height and width, stride height and
width, dilation height and width, padding top and left.

## DepthwiseConv2dRefusesARankFourWeight

Taps of the shape [3, 3, 3, 1] make the emitter fail with `InvalidDescription`, and the node count does not
change.

## DepthwiseConv2dRefusesTapsOfAnotherWindowOrChannelCount

Runs once for each row of `Small_DepthwiseTapsRefusal`: taps of the shapes [5, 3, 3],
[3, 5, 3] and [3, 3, 4] each make the emitter fail with `InvalidDescription` against the 3x3
geometry and three channels, and the node count does not change.

## DepthwiseConv2dRefusesAnNCHWInput

An input converted to NCHW with `layout_convert` makes the emitter fail with `InvalidDescription`.

## DepthwiseConv2dRefusesTapsOfAnotherDType

A `Float32` input with `Float64` taps makes the emitter fail with `InvalidDescription`.

## DepthwiseConv2dRefusesAWindowThatDoesNotFit

A 3x3 window without padding over a [2, 2, 2, 3] input makes the emitter fail with `InvalidDescription`.

## BackwardInputWritesItsIdentityOverGradientAndTapsInOrder

The result's producer is one `Ops::K_DEPTHWISE_CONV2D_BACKWARD_INPUT` node that reads the
gradient and then the taps.

## BackwardInputRecoversTheForwardInputShape

From a [2, 3, 3, 3] gradient, stride 2 and the input shape [2, 5, 5, 3], the result has the
shape [2, 5, 5, 3], the layout NHWC and the element type `Float32`.

## BackwardInputRefusesAGradientOnAnotherGrid

Runs once for each row of `Small_DepthwiseGridRefusal`. For the input shape [2, 5, 5, 3],
gradients of the shapes [2, 4, 5, 3], [2, 5, 5, 4] and [2, 5, 3] each make the emitter fail
with `InvalidDescription`, and the node count does not change.

## BackwardWeightWritesItsIdentityOverGradientAndInputInOrder

The result's producer is one `Ops::K_DEPTHWISE_CONV2D_BACKWARD_WEIGHT` node that reads the
gradient and then the forward input.

## BackwardWeightYieldsTheTapShapeInTheOperandsDType

Over `Float64` operands the result has the shape [3, 3, 3], the layout NHWC, the element type
`Float64` and the lifetime `Activation`.

## BackwardWeightRefusesMismatchedBatchChannelsOrDType

Runs once for each row of `Small_DepthwiseWeightRefusal`. Against a [2, 5, 5, 3] gradient, an
input of another batch, of another channel count or of another element type makes the emitter
fail with `InvalidDescription`, as does a rank-3 gradient. The node count does not change.

Suites: `Small_ElementwiseOps`, `Small_BinaryEmitter`, `Small_UnaryEmitter`,
`Small_LessEqualMask`, `Small_InputReadingGradient` and `Medium_ActivationBackwardDeathTest`.

Tests the nodes the builder emits for the elementwise, comparison, selection and constant
operations.

This file needs no device. Every case in these suites calls an emitter of
`modules/core/graph/include/SushiAI/graph/builder.hpp` on a host-side graph and reads the node and the value it
wrote. The emitters are `div`, `minimum`, `maximum`, `less_equal`, `abs`, `atan`, `softplus`,
`silu`, `select`, `activation_backward`, `constant` and `constant_like`. The cases that concern
several emitters are parameterised suites over a table, so a failure names the emitter in the
test name. `test_backward.cpp` covers the backward rules of the same operations.

## BinaryEmitter and UnaryEmitter

`BinaryEmitter` holds a label, the identity an emitter must write and a pointer to a
two-operand member of `GraphBuilder`. `UnaryEmitter` is the same for one operand.

## K_BINARY_EMITTERS

`K_BINARY_EMITTERS` lists `div`, `minimum`, `maximum` and `less_equal` with K_DIV, K_MINIMUM,
K_MAXIMUM and K_LESS_EQUAL.

## K_UNARY_EMITTERS

`K_UNARY_EMITTERS` lists `abs`, `atan`, `softplus`, `silu` and `mish` with K_ABS, K_ATAN,
K_SOFTPLUS, K_SILU and K_MISH.

## K_INPUT_READING_GRADIENTS

`K_INPUT_READING_GRADIENTS` lists K_SILU_BACKWARD, K_MISH_BACKWARD and K_SOFTPLUS_BACKWARD, the three activation
gradients that read the forward input.

## small_nchw_input

`small_nchw_input` declares a [2, 2, 2, 2] input and converts it to NCHW. Every extent is 2, so the
permuted shape equals the original and two such values still agree in shape.

## chain_through_every_emitter

`chain_through_every_emitter` chains a value through all four two-operand emitters and all four
single-operand ones and ends in a `select` on a `less_equal` mask.

## expect_produced_by

`expect_produced_by` expects a value to be the single result of a node of a given operation
that reads a given operand list in order.

## expect_described_like

`expect_described_like` expects a value to have the shape, element type and layout of another
value and the lifetime ACTIVATION.

## BinaryEmittersWriteTheirIdentityOverBothOperandsInOrder

Runs once per emitter of `Small_BinaryEmitter`. The emitter writes one node of its own
identity whose inputs are `a` then `b`.

## BinaryEmittersKeepShapeDTypeAndLayout

Runs once per emitter of `Small_BinaryEmitter`. With two FLOAT64 NCHW operands, the result has
the first operand's shape and is FLOAT64 and NCHW.

## BinaryEmittersRejectUnequalShapesWithoutBroadcasting

Runs once per emitter of `Small_BinaryEmitter`. The emitter fails with `InvalidDescription`
for a [4, 3] operand with a [4, 1] one, in both orders, and with a [3] one. These are the pairs
a broadcasting library accepts. The node count is unchanged after the three calls.

## BinaryEmittersRejectUnequalDtypes

Runs once per emitter of `Small_BinaryEmitter`. The emitter fails with `InvalidDescription`
for a FLOAT32 operand with a FLOAT64 one, in both orders.

## LessEqualYieldsAMaskInTheOperandsOwnDType

Runs once per element type of `Small_LessEqualMask`. The result of `less_equal` is FLOAT32 for
FLOAT32 operands and FLOAT64 for FLOAT64 ones. The mask has no element type of its own, which
is what lets `mul` and `select` read it beside a value of the same type.

## UnaryEmittersWriteTheirIdentityOverTheirOperand

Runs once per emitter of `Small_UnaryEmitter`. The emitter returns a value other than its
operand, written by one node of its own identity that reads the operand.

## UnaryEmittersKeepShapeDTypeAndLayout

Runs once per emitter of `Small_UnaryEmitter`. With a FLOAT64 NCHW operand, the result has the
operand's shape and is FLOAT64 and NCHW.

## SelectReadsItsConditionThenBothBranches

`select(condition, a, b)` writes one K_SELECT node whose inputs are the condition, `a` and `b`,
in that order.

## SelectKeepsShapeDTypeAndLayout

With three FLOAT64 NCHW operands the result has the shape, element type and layout of `a`.

## SelectRejectsAConditionOfAnotherShape

A [4, 1] condition over [4, 3] branches fails with `InvalidDescription`, and the node count is unchanged.

## SelectRejectsAConditionOfAnotherDType

An INT64 condition over FLOAT32 branches fails with `InvalidDescription`.

## SelectRejectsBranchesOfUnequalShape

A [4, 3] branch with a [4, 1] branch fails with `InvalidDescription` in both orders.

## SelectRejectsBranchesOfUnequalDType

A FLOAT32 branch with a FLOAT64 branch fails with `InvalidDescription` in both orders.

## ActivationBackwardEmitsTheInputReadingGradients

Runs once per gradient of `Small_InputReadingGradient`, K_SILU_BACKWARD, K_MISH_BACKWARD and
K_SOFTPLUS_BACKWARD. `activation_backward(gradient, dy, x)` writes one node of that identity
whose inputs are `dy` then `x`, and the result is described like `dy`.

## InputReadingGradientsRejectAGradientOfAnotherShape

Runs once per gradient of `Small_InputReadingGradient`. A [4, 1] `dy` with a [4, 3] `x` fails
with `InvalidDescription`.

## InputReadingGradientsRejectAGradientOfAnotherDType

Runs once per gradient of `Small_InputReadingGradient`. A FLOAT32 value with a FLOAT64 one
fails with `InvalidDescription`, in both orders.

## ActivationBackwardRejectsAnIdentityThatIsNotAnActivationGradient

Runs once per identity of `Medium_ActivationBackwardDeathTest`, each in a child process.
`activation_backward` stops the process, reporting "is not an activation gradient", when the
identity is K_SILU, K_SOFTPLUS or K_DIV. The first two are forward identities of
`Ops::K_ACTIVATIONS` and the third is not in the table.

## FinaliseAcceptsAGraphUsingEveryEmitter

Two NCHW inputs go through `chain_through_every_emitter`, and the chain is accepted by the
builder. `Graph::finalise()` then returns success.

## FinaliseRejectsOperandsInTwoLayouts

Runs once per emitter of `Small_BinaryEmitter`. A node that reads one NCHW operand and one NHWC
operand is emitted, and `finalise()` returns `InvalidDescription`. The emitter itself accepts
the pair because the shapes are equal.

## FinaliseRejectsASelectConditionInAnotherLayout

A `select` with an NHWC condition over NCHW branches is emitted, and `finalise()` returns
`InvalidDescription`.

## ResultsOfAParameterRequireAGradient

After `finalise()`, `silu(div(weight, constant))` requires a gradient and
`atan(maximum(constant, constant))` over an input does not.

## AComparisonOfAParameterRequiresNoGradient

After `finalise()`, the mask `less_equal(weight, bound)` requires no gradient, and neither does
a `select` that reads it as its condition over two inputs.

## ConstantWritesAnOperandFreeNodeHoldingItsValue

`constant([4, 3], 1e-7, FLOAT64)` writes one K_CONSTANT node with no input. Attribute slot 0
holds 1e-7 exactly, because the builder copies the value, and the value is [4, 3], FLOAT64,
NHWC and ACTIVATION. `K_VALUE` is a constant local to the case.

## ConstantRejectsAnElementTypeThatIsNotRealFloating

`constant` fails with `InvalidDescription` for INT64 and for COMPLEX32, and the node count and the value count are
unchanged.

## ConstantLikeCopiesShapeDTypeAndLayoutWithoutReadingItsOperand

`constant_like(x, 0.5)` over a FLOAT64 NCHW value writes a K_CONSTANT node with no input whose
result is described like `x`. The value it names is not an operand of the node.

## ConstantLikeRejectsAValueThatIsNotRealFloating

`constant_like` over an INT64 value fails with `InvalidDescription`, and the node count and the value count are
unchanged.

## AConstantLikeAValueIsAnOperandThatFinaliseAccepts

`add(x, constant_like(x, 1e-7))` over an NCHW input passes `finalise()`, and the sum requires
no gradient.

## ZerosStillWritesTheZeroIdentity

`zeros` and `zeros_like` each write a K_ZERO node with no input. K_ZERO and K_CONSTANT are two
identities.

Suites: `Small_GatherOps`, `Small_ScatterAddRefusal`, `Small_GatherCastPass` and
`Small_GatherCastPassType`.

Tests `GraphBuilder::gather_rows` and `GraphBuilder::scatter_add_rows`: the node each emits,
the result shape and the operands each refuses. The table has 7 rows of length 3. A refusal is
`InvalidDescription`, leaves the node count unchanged and sets `has_refusal()`.

## GatherRowsWritesItsIdentityOverTheTableAndTheIndex

Over a [7, 3] table and a [5] int32 index the call is ok and the result is the one output of a
GATHER_ROWS node that reads the table and then the index. The result has the shape [5, 3], the
type float32 and the lifetime `Activation`.

## GatherRowsAppendsTheRowLengthToAnIndexOfAnyRank

Over a float64 table, a [2, 4] index gives a float64 [2, 4, 3] value and a [2, 1, 3, 1, 2]
index gives a [2, 1, 3, 1, 2, 3] value.

## GatherRowsRefusesATableThatIsNotRankTwo

A [7] table is refused with "rank-2 [V, D] table" and a [7, 2, 3] table with "[7, 2, 3]".

## GatherRowsRefusesAnIndexThatIsNotAnInteger

A float32 index is refused with "INT32 or INT64 index".

## GatherRowsAcceptsAnInt64Index

A [5] int64 index over the table gives a [5, 3] result that one GATHER_ROWS node produces from the
table and the index, as an int32 index does.

## GatherRowsRefusesATableThatIsNotFloating

An int32 table is refused with "half, float32 or float64 table".

## GatherRowsRefusesAnIndexWhoseResultWouldPassTheHighestRank

An index of rank `K_MAX_RANK`, shaped [1, 1, 1, 1, 1, 1], is refused with "rank 1 to 5".

## ScatterAddRowsWritesItsIdentity

Over [2, 4, 3] float64 rows and a [2, 4] index, `scatter_add_rows` with 7 table rows is ok.
The result is the one output of a SCATTER_ADD_ROWS node that reads the rows and then the
index.

## ScatterAddRowsYieldsTheTableShapeDTypeAndLifetime

For the same call the result has the shape [7, 3], the type float64 and the lifetime
`Activation`.

## ScatterAddRowsRefusesOperandsThatDoNotFit

Runs once for each of the five rows of `Small_ScatterAddRefusal`: rank-1 rows ("rank 2 or
more"), int32 rows ("half, float32 or float64 rows"), a float32 index ("INT32 or INT64 index"), a [4]
index for five rows ("one index per row") and a row count of 0 ("a table of 0 rows").

## ScatterAddRowsAcceptsAnInt64Index

Over [2, 4, 3] float64 rows and a [2, 4] int64 index, `scatter_add_rows` with 7 table rows gives
a [7, 3] result that one SCATTER_ADD_ROWS node produces from the rows and the index.

## AnInt32InputLeafRequiresNoGradient

After `graph.finalise()` the int32 index has the lifetime `Input` and does not require a
gradient, and the gathered value does.

## The cast pass over a gather

`Small_GatherCastPass` builds a gather over a [7, 3] float32 table and an int32 index, feeds
it to a `matmul`, and runs `Graph::insert_casts` under a `MixedPrecisionPolicy`. Its cases
check one promise each. Five cases follow.

## EachValueEndsInItsDeclaredTypeOrTheNarrowedOne

Runs once per row of `Small_GatherCastPassType`. The index is int32, the table and the
gathered value are float32 and the `matmul` that reads the gathered value is `Half`.

## TheGatherStillReadsTheTableAndTheIndex

The gather is still a GATHER_ROWS node that reads the table and then the index.

## NoCastReadsTheIndex

No reported cast has the index as its source.

## NoCastIsAddedAtTheGather

No reported cast has GATHER_ROWS as its operation.

## NoValueDisagreesWithThePolicyAfterTheCastPass

`find_dtype_mismatches` is empty.

Suites: `Small_LayerNormOps` and `Small_LayerNormRefusal`.

Tests `GraphBuilder::layer_norm` and `GraphBuilder::layer_norm_backward`. The leaves are a
[2, 3, 4] input, a [4] gain and a [4] bias, and the epsilon is 1e-5. A refusal is
`InvalidDescription`, leaves the node count unchanged and sets `has_refusal()`.

## LayerNormWritesItsValueAndTheTwoRowStatistics

Over float64 leaves the call is ok and emits one LAYER_NORM node that reads x, the gain and the
bias and writes the output, the saved mean and the saved inverse deviation, with the epsilon in
attribute slot 0. The output has the shape [2, 3, 4] and both saves the shape [6]. The output
and the saved mean are float64, the output has the lifetime `Activation` and the graph has no
refusal.

## ARankOneInputIsOneRow

Over a [4] input the output has the shape [4] and the saved mean the shape [1].

## LayerNormRefusesOperandsThatDoNotFit

Runs once for each of the four rows of `Small_LayerNormRefusal`: an int32 input ("half,
float32 or float64 input"), a [3] gain ("gamma as [4]"), a float64 bias under a float32 input
("beta as [4] of float32") and an epsilon of 0 ("epsilon must be positive").

## LayerNormBackwardWritesTheThreeGradients

`layer_norm_backward` is ok and emits one LAYER_NORM_BACKWARD node that reads dy, x, the gain,
the saved mean and the saved inverse deviation and writes dx, dgamma and dbeta, of the shapes
[2, 3, 4], [4] and [4].

## LayerNormBackwardRefusesOperandsThatDoNotFit

A [6, 4] gradient is refused with "operand of [2, 3, 4]" and a [4] saved mean with "operand of
[6]".

Suites: `Small_LogSoftmaxOps` and `Small_LogSoftmaxRefusal`.

Tests `GraphBuilder::log_softmax_backward`.

## TheGradientWritesItsIdentity

Over a [4, 3] float64 gradient and the `log_softmax` of a [4, 3] float64 input, the call is ok
and emits one LOG_SOFTMAX_BACKWARD node that reads the gradient and then the
log-probabilities. The graph has no refusal.

## TheGradientKeepsShapeDTypeAndLifetime

For the same call the result has the shape [4, 3], the type float64 and the lifetime
`Activation`.

## TheGradientRefusesOperandsThatDoNotFit

Runs once for each of the four rows of `Small_LogSoftmaxRefusal`, each failing with
`InvalidDescription`: rank-3 operands ("rank-2 log-probabilities"), int32 operands ("half,
float32 or float64 log-probabilities"), a [4, 5] gradient ("[4, 5]") and a float64 gradient
under float32 log-probabilities ("a gradient like them"). After each the node count is
unchanged and `has_refusal()` is true.

Suites: `Small_BiasAddDiagnostic`, `Small_Diagnostics` and `Medium_DiagnosticsDeathTest`.

Tests the messages of the refusals: each names the operation, the operands' shapes or element
types, and the part that does not line up.

## MatmulContractionMismatchNamesBothInnerExtents

A [4, 5] operand against a [7, 3] one is refused with "MATMUL contracts 5 against 7" and both
shapes.

## MatmulRejectsARank1OperandAndPrintsWhatItGot

A rank-1 operand on either side of a rank-2 one is refused with "MATMUL needs two rank-2
operands" and both shapes.

## MatmulNamesBothDtypesWhenTheyDisagree

A float32 operand against a float64 one is refused with "MATMUL needs operands of one element
type" and both type names.

## BiasAddNamesTheAxisThatDoesNotLineUp

Runs once for each row of `Small_BiasAddDiagnostic`: a [5] bias over a [4, 3] operand ("BIAS_ADD
bias has 5 entries", "[4, 3]", "3 columns"), a [1, 3] bias ("BIAS_ADD needs a rank-1 bias",
"[1, 3]") and a rank-1 left operand ("BIAS_ADD needs a rank-2 left operand", "[3]").

## SumRowsAndLogSoftmaxRejectARank1Operand

`sum_rows` and `log_softmax` over a [6] operand are refused, each naming itself and "[6]".

## ElementwiseOperationsNameBothShapesAndBothDtypes

`add`, `sub`, `mul` and `accumulate` over unequal shapes, and `mul` over two element types, are
refused with the operation's name and the shapes or types.

## NLLLossNamesTheShapeItCannotServe

`nll_loss` over operands of two shapes, and over rank-1 operands, is refused with its name and
the shapes.

## ActivationBackwardRefusesAnOperationThatIsNotOne

`activation_backward` with K_RELU stops the process, naming "sushiai.relu" and "is not an
activation gradient". It runs in `Medium_DiagnosticsDeathTest`.

Suites: `Small_RefusalFamilies`.

Tests the refusal of each emitter family that the cases above do not reach. Each call fails with
`InvalidDescription` and the named part of its message, leaves the node count as it was and sets
`has_refusal()`, through `expect_refused`.

## RefusalBench, window_2x2 and window_9x9

`RefusalBench` holds a graph and a builder over it and declares an NHWC [2, 4, 4, 3] image.
`window_2x2` is a 2x2 window of unit stride, and no 4x4 input holds the 9x9 window `window_9x9`.

## WindowHelpersReturnTheirRefusal

`window_extents` refuses a zero stride ("positive stride") and a window the input does not hold
("fit its padded input"). `upsampled_extents` refuses a zero scale and a product beyond 64 bits.
A 2x2 window over a 4x4 input yields 3x3.

## AFailedOperandPassesThroughWithoutANode

A refused `reshape` passed to `matmul` and that result to `relu` comes back as the same failure
block, with no node added and `has_refusal()` true.

## ScaleActivationCastAndLayoutEmittersRefuse

`dynamic_scale` with a two-element factor, `leaky_relu` with slope 1, `cast` of an INT32 value,
`cast_into` across two shapes, `layout_convert` of a rank-2 value and `reshape` to another
element count.

## WindowEmittersRefuse

`im2col`, `im2col_with_extents`, `col2im`, `col2im_with_extents`, `conv2d`, `maxpool2d`,
`maxpool2d_with_extents`, `avgpool2d`, `upsample2d`, `spatial_mean` and the gradients of the
three pools, the upsampling and the spatial mean, each over one operand or window that does not
fit.

## ChannelAndBatchNormEmittersRefuse

`concat_channels` with no operand and with two that disagree on H, `slice_channels` past the
last channel, `channel_affine` with a [4] beta over three channels, `sum_channels` of a rank-2
value, `batchnorm2d` with a zero epsilon and with a float64 beta, `batchnorm2d_backward` with a
rank-2 gradient, and `batchnorm_fold` with a [4] beta.

Suites: `Small_NewOperationEmitters`.

Tests the emitters added with the graph capabilities, over one bench of a [4, 5] matrix, a [2, 4, 5]
cube, an INT32 and an INT64 [4] index, a float32 [4] value and a [1, 2, 3, 2] image.

## SqrtAndLogWriteTheirIdentityDescribedLikeTheirOperand

`sqrt` and `log` of the matrix each write one node of their identity over the matrix, and the
result copies the matrix's shape, type and layout as an activation.

## PowKeepsItsExponentInSlotZero

`pow(matrix, -0.5)` writes a POW node whose attribute slot 0 holds -0.5.

## UpsampleBilinearMultipliesTheSpatialExtentsAndKeepsItsScales

`upsample2d_bilinear(image, 3, 2)` gives a [1, 6, 6, 2] value with the scales 3 and 2 in slots 0
and 1; the backward emitter over it, to the [1, 2, 3, 2] shape, writes the gradient identity.

## UpsampleBilinearRefusesAScaleBelowOneAndAnOperandOfTheWrongRank

A scale of 0 is refused with "scales of at least one" and a rank-2 operand with "rank-4"; no node
is left behind and the graph holds a refusal.

## ArgmaxRowsYieldsAnInt64ColumnPerRow

The matrix gives an INT64 [4] value. The cube and the INT32 index are each refused with "rank 2".

## TheDetectionDecodesDeclareARowPerCell

Two images of a 3 by 4 grid are 24 rows: `[24, 4]` boxes, `[24, 2]` scores and `[24]` best scores.
`top_rows(matrix, 3)` gives an INT64 `[4, 3]` value.

## TheDetectionDecodesRefuseWhatDoesNotFit

14 channels hold no four sides of bins, and a cube has no grid. Six of five columns, slot 2 of a head
of two slots and a class count that does not divide the channels are refused too.

## TakeAlongAndPutAlongWriteTheirIdentitiesOverAnIndexPerRow

`take_along(matrix, index)` gives an [4] value, and `put_along(values, wide_index, 5)` gives a
[4, 5] value with 5 in attribute slot 0. An INT64 index is accepted.

## TakeAlongAndPutAlongRefuseAnIndexThatDoesNotFit

A float32 index is refused with "INT32 or INT64 index", a rank-3 value with "rank 2" and a
column count of 0 with "at least one column".

## BroadcastKeepsItsSideInFlagZeroAndTheTensorsDescription

`broadcast_sub` with a [2, 4] vector on the leading side and `broadcast_div` with a [4, 5] vector
on the trailing side each write their identity over [tensor, vector], copy the tensor's
description, and `broadcast_side` reads the side back from the node.

## BroadcastRefusesAVectorThatDoesNotFit

A FLOAT64 vector is refused with "element type", a leading vector declared trailing with
"a suffix", and a cube taken as the vector of a matrix with "a prefix".

## TransposePermutesThePerSampleExtentsAndKeepsThePermutation

`transpose` of the [2, 4, 5] cube by (1, 0) gives a [2, 5, 4] float32 value produced by K_TRANSPOSE
from the cube, and the node holds 1 in attribute slot 0 and 0 in slot 1.

## TransposeRefusesAPermutationThatDoesNotFit

Five refusals, each leaving no node behind: a rank-1 value, "batch axis"; a one-entry permutation
and a repeated entry over the cube, "per-sample axes"; an INT32 [2, 3, 4] value, "half, float32 or
float64"; and the reversal of the five per-sample axes of a [1, 2, 3, 2, 3, 2] value, which no
neighbours join into fewer than five runs, so the copy refuses it with "runs of axes".

## SumAlongYieldsTheKeptShapeOnEitherSide

`sum_along` of the cube to [2, 4] on the leading side and to [4, 5] on the trailing side give those
shapes, and the trailing node holds its side.

Suites: `Small_DetectionLossEmitters`.

## OneBinASideYieldsTheBoxSumAlone

`free_box_loss` over `[1, 2, 3, 4]` distances yields a 1-element box sum and no distribution sum.

## SeveralBinsYieldBothSumsFromOneNode

Over `[1, 2, 3, 20]` logits, five bins a side, both 1-element sums come from the same node.

## BoxValuesOfAnotherShapeAreRefused

Five bins without bin weights, and a mask of one channel, are refused by name.

## LogisticTargetsOfAnotherShapeAreRefused

`logistic_loss` of `[2, 3]` logits against `[3, 2]` targets returns `InvalidDescription`.
