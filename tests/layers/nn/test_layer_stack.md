# tests/layers/nn/test_layer_stack.cpp


Suites: `Small_LayerStack`, `Small_LayerStackTrace`, `Small_LayerStackOutputShape`,
`Medium_LayerStackDeathTest`.

Tests the runtime layer seam: LayerStack, LayerAdapter and the shape the factories thread.

This file needs no device. A LayerStack is host-lane, and the first property this file pins,
that it names its parameters exactly as Sequential does, is a property of the walk and not of
any memory. The second is the per-sample `Shape` that `NN::Layer::output_shape()` reports
and `NN::build_layer_stack` hands from each layer to the next factory.

The comparison is written as "trace both, walk both, compare the two lists" and not as "check
LayerStack produces these literal names", so it fails if either path changes its naming. A test
against literals would let both drift together and still pass.

## chain_row

`chain_row` returns one `Config::LayerSpec` of a given type and attributes that reads one given
source row.

## K_GOOD_MODEL

`K_GOOD_MODEL` is the model file of 6 inputs, `linear` 8, `gelu` and `linear` 4.

## stack_from_adapters, stack_from_a_model_file, stack_from_a_hand_built_chain, stack_with_an_image_tail

Each builds a stack for a row of the parametrised cases: from adapters, from `K_GOOD_MODEL`, from
`hand_built_chain` and from `make_stack` with a rank-3 `GELU` on its end.

## hand_built_chain

`hand_built_chain` fills a `Config::ModelSpec` field by field, with no parser involved: the
input shape [6] and the rows `linear` 8, `gelu` and `linear` 4. Row 0 reads
`Config::K_MODEL_INPUT` and each later row reads the row above it.

## NamesItsParametersExactlyAsSequentialDoes

The second `EXPECT_EQ` states the names once as literals too, so the `expected` list that both
walks are compared through cannot become trivially equal by both paths going empty.

## OutputFeaturesIsTheLastLayersWidth

The stack of `make_stack` reports 4 output features. The size and the emptiness of a stack are
getters, and no test reads them.

## Small_LayerStackTrace.TracesTheLayersInOrder

Two rows, a stack built by hand from adapters and a stack that `build_layer_stack` makes from
`K_GOOD_MODEL`. `forward` of either over a [4, 6] input gives a [4, 4] value.

## RefusesToTraceWhenEmpty

`forward` of an empty stack returns `InvalidDescription` with a message holding "no layers" and "identity".

## Medium_LayerStackDeathTest.AnEmptyStackStopsTheProcessOnAnOutputWidth

A death test, so it is medium. `output_features` of an empty stack stops the process with a report holding "no layers".

## Medium_LayerStackDeathTest.ANullLayerStopsTheProcess

`push(nullptr)` stops the process with a report holding "null layer" and "index 0".

## ALayerInRangeReportsItsWidth

On a stack of three layers `layer(2).output_features()` is 4.

## Medium_LayerStackDeathTest.AnOutOfRangeLayerIndexStopsTheProcess

On a stack of three layers `layer(3)` stops the process with a report holding "layer 3" and
"holds 3".

## TracingTwiceDoesNotDuplicateParameters

`Parameter::declare` is idempotent, and the run-time path must inherit that and not reintroduce
the duplicate-on-retrace bug at this layer. Both traces go into one graph, because a
parameter's id names a value in the graph that declared it. Retracing into a second graph would
reuse an index that means something else there.

## AnAdapterBuiltFromAWidthReportsARankOneShape

A `LayerAdapter<Linear>` constructed with the width 8 reports the shape [8] and
`output_features()` 8. `make_stack` builds its layers through this constructor.

## Small_LayerStackOutputShape.ReportsTheLastLayersOutputShape

Three rows over the two overloads. `output_shape()` of the built chain is [4]; of a stack with a
`GELU` adapter of shape [2, 2, 1] pushed after `make_stack` it is [2, 2, 1]; and
`output_shape([6])` over the built chain is [4].

## Medium_LayerStackDeathTest.AnEmptyStackStopsTheProcessOnAnOutputShape

`output_shape()` of an empty stack stops the process with a report holding "no layers" and "output
shape".

## BuildLayerStackThreadsEachOutputShapeIntoTheNextLayer

The spec of `hand_built_chain` builds three layers that report [8], [8] and [4]. The last
layer is cast to `LayerAdapter<Linear>` and its `in_features` is 8, the width the activation
before it reported. The spec never states that number, so it can only come from the shape
`build_layer_stack` hands on.

## BuildLayerStackSeedsTheChainFromTheInputShape

The spec of `hand_built_chain` has its `input_shape` replaced by [5]. The first layer's
`in_features` is 5, so `build_layer_stack` seeds the chain from the shape.

## BuildLayerStackRefusesAHandBuiltRowWithoutASource

With the `from` list of row 1 cleared, `build_layer_stack` returns `InvalidDescription` with a message containing
"layer 1 'gelu'" and "the row before it".

## Medium_LayerStackDeathTest.AnEmptyStackStopsTheProcessOnAnOutputShapeOfAnInput

`output_shape([6])` of an empty stack stops the process with a report holding "no layers" and
"output shape".

## AnActivationFactoryKeepsARankThreeInputShape

`NN::make_gelu` given the per-sample shape [4, 4, 3] returns a layer that reports [4, 4, 3]
and 48 features. A factory that reduced its input to a width would report [48].

## ALinearFactoryRefusesARankThreeInputAndNamesFlatten

`NN::make_linear` given [4, 4, 3] returns `InvalidDescription` with a message containing the context, "[4, 4, 3]"
and "flatten".

## ALinearFactoryAcceptsARankOneInput

Given [48], the same object builds.

## ChainsLayerWidthsFromTheInputFeatures

The activation preserves the width it was handed, which is why the file never states a width
for it.

## AnUnknownLayerTypeListsEveryTypeThisBuildHas

The model names a layer type "hologram", which no layer row carries. The
message contains "hologram", "layer type", "'linear'" and "'gelu'". The unknown type has to
be a name the registry does not hold, and "conv2d" is a layer row.

## AMisspelledKeyOnLinearIsRejectedByItsFactory

A `linear` row that spells "unitss" returns `InvalidDescription` with "layer 0 'linear'" and
"'unitss'".

## AStrayKeyOnGeluIsRejectedByItsFactory

A document that writes a width onto an activation returns `InvalidDescription` with "layer 0 'gelu'"
and "'units'". An activation takes no attributes, so that width is an error and not a line that
does nothing.

## ALayerFactoryRefusesANonPositiveWidth

A `linear` row with `units` 0 makes `build_layer_stack` raise an error holding
"layer 0 'linear'" and "'units'".

## UseBiasDefaultsToTrueAndCanBeTurnedOff

After a trace, a `linear` row has two parameters, and one with `use_bias` false has one.
