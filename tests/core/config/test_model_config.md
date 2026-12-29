# tests/core/config/test_model_config.cpp

Suites: `Small_ModelConfig`.

Tests `Config::parse_model` of `modules/core/config/include/SushiAI/config/model_config.hpp` over
JSON texts. The three cases of the extra inputs are described in [`README.md`](README.md).

`Config::K_MODEL_VERSION` is 3. A version 1 document carries the key `sushiai_model` and an `input`
of `features`. A later one carries `format_version`, an `input` of `shape`, an optional `from` on
each row, and the optional top-level keys `defaults` and `outputs`. Both parse to one
`Config::ModelSpec`, in which every row holds its sources as absolute row indices and the model
input is `Config::K_MODEL_INPUT`, which is -1.

## K_FIRST_VERSION_MODEL

`K_FIRST_VERSION_MODEL` is a version 1 document of five rows over 784 features: `unflatten` to 28 by
28 by 1, `conv2d` of 8 filters and kernel 3 with a bias, `relu`, `flatten` and `linear` of 10 units.

## K_REWRITTEN_MODEL

`K_REWRITTEN_MODEL` is the same model written as version 2, with the input shape [784] and `"from":
-1` on every row.

## scalar_text

`scalar_text` renders one scalar attribute as "int n", "bool true", "bool false" or "string s", and
any other kind as its kind name.

## spec_text

`spec_text` renders a `ModelSpec` as text: one line for the input shape and feature count, one line
per row with its type, its sources as `node:'port'` and its attributes, and one line per output. Two
specs compare equal as text when every one of those fields agrees.

## current_model_from

`current_model_from` wraps a `layers` array, and optionally more top-level keys, in a version 2
document whose input shape is [6].

## ParsesAModelAndSeparatesEachLayersTypeFromItsAttributes

`K_GOOD_MODEL` parses to 6 input elements and the rows `linear`, `gelu`, `linear`. "type" is gone
from the attributes, so no factory has to allow the key that selected it.

## AMissingModelVersionIsAnErrorThatSaysWhy

A model document without `sushiai_model` returns `InvalidFile` with a message holding
"sushiai_model" and "misread".

## AnUnknownTopLevelModelKeyIsAnError

A version 1 document with the key `optimizer` returns `InvalidDescription` with a message holding
"'optimizer'" and "'layers'".

## AModelWithNoLayersIsAnError

An empty `layers` array returns `InvalidDescription` with a message holding "no layers".

## ANonPositiveInputWidthIsAnError

`features` 0 returns `InvalidDescription` with a message holding "'features'" and "positive".

## ALayerThatIsNotAnObjectIsAnError

A layer given as the string "linear" returns `InvalidDescription` with a message holding "layer 0"
and "a string".

## AVersionOneDocumentParsesToTheSameSpecAsItsVersionTwoRewrite

`spec_text` of the two documents is equal. The expected text is asserted as a literal too: the input
is [784] with 784 features, row 0 reads -1, each later row reads the row above it, and the one
output is row 4 with no port and no name.

## AVersionTwoInputShapeKeepsItsRankAndCountsItsElements

The input shape [28, 28, 1] is kept at rank 3 and its `num_elements()` is 784.

## AnEmptyOrNonPositiveInputShapeIsAnError

An empty `shape` returns `InvalidDescription` with a message containing "'input' 'shape'" and
"empty". The shape [28, 0, 1] returns `InvalidDescription` with "'shape' entry 1" and "positive". A
version 2 input that states `features` returns `InvalidDescription` with "'features'" and "'shape'".

## TheInputElementTypeIsFloat32UnlessTheFileStatesInt32

A version 2 document without `dtype`, and one with `dtype` "float32", both parse to an input of
`Float32`. One with "int32" parses to `Int32`.

## TheInputFitIsKeptAsTheFileStatesIt, TheInputFitMayBeTheDarknetLetterbox

Without `fit` the spec holds the empty name. "resize" and "darknet_letterbox" are kept as written.

## AnInputFitOutsideTheListIsAnError

The `fit` "crop" returns `InvalidDescription` with a message holding "'input' 'fit'", "'crop'" and
the three names a file may state. The `fit` 1 returns one holding "'input' 'fit'".

## AnInputElementTypeOutsideTheListIsAnError

The `dtype` "int64" returns `InvalidDescription` with a message holding "'input' 'dtype'", "'int64'"
and "'float32', 'int32'". The `dtype` 32 returns one holding "'input' 'dtype'".

## AnInputShapeAboveTheRankLimitIsAnError

A shape of `K_MAX_RANK` + 1 extents returns `InvalidDescription` with "'shape'" and "at most".

## AnInputShapeAboveTheElementLimitIsAnError

The shape [4294967296, 4294967296], whose product is 2^64, returns `InvalidDescription` with
"'shape'", "entry 1" and "more elements".

## AModelRootThatIsNotAnObjectIsAnError

The document `[1]` returns `InvalidFile` with a message containing "model.json", "'format_version'"
and "an array".

## AVersionAboveTheNewestIsRefusedWithBothNumbers

`"format_version": 4` returns `InvalidFile` with a message containing "model.json", "version 4" and
"version 3". `"sushiai_model": 2` returns one containing "version 2" and "version 1".

## FormatVersionOneIsRefusedAndNamesTheVersionOneKey

`"format_version": 1` returns `InvalidFile` with a message containing "'format_version'" and
"'sushiai_model'". Version 1 files carry the second key and never the first.

## AVersionOneDocumentRefusesTheVersionTwoKeys

Each returns `InvalidDescription`: a row with `from` ("layer 1", "'from'" and "version 1"), a
`defaults` block ("'defaults'" and "'layers'") and a `task` ("'task'" and "'layers'").

## EachFromFormResolvesToAnAbsoluteRow

Six rows use every form of `from`. An absent `from` on row 0 and the string "input" resolve to -1.
The number -1 resolves to the row above. An array `[-1, 0]` on row 3 resolves to rows 2 and 0. An
object `{"node": 3, "port": "boxes"}` resolves to row 3 with that port. An array may mix objects,
"input" and a relative object. The whole spec is compared as text. Row 0's source is
`K_MODEL_INPUT`, and "from" is not among row 3's attributes.

## ANegativeFromOtherThanMinusOneNamesTheRow

`"from": -2` on row 2 returns `InvalidDescription` with a message containing "layer 2 of
'model.json'", "'from'" and "row -2". `{"node": -3}` inside an array returns `InvalidDescription`
with the layer and "row -3".

## AForwardReferenceNamesTheRow

`"from": 2` on row 1 returns `InvalidDescription` with "layer 1 of 'model.json'", "row 2" and "above
row 1". `"from": [0, 1]` on row 1, which names the row itself, returns `InvalidDescription` with the
layer and "row 1".

## AnUnknownKeyOrFormInAFromEntryNamesTheRow

Each of five `from` entries on row 1 returns `InvalidDescription` with "layer 1 of 'model.json'" and
one more needle: the key `prot` with "'prot'" and "'port'"; the string "previous" with "'previous'"
and "'input'"; an empty array with "empty"; the number 0.5 with "it is a number"; and an empty
`port` string with "'port'" and "empty string".

## AnUnknownTopLevelKeyOfAVersionTwoDocumentIsAnError

A top-level key `output` returns `InvalidDescription` with a message containing "'output'",
"'outputs'" and "'defaults'".

## ADefaultFillsAnOmittedKeyOfItsTypeOnly

The `defaults` block gives `conv` rows `bn_momentum` 3 and `kernel` 5. A `conv` row that states only
`filters` ends with the keys `filters`, `bn_momentum` and `kernel` and the values 3 and 5. The
`relu` row receives no key.

## ADefaultNeverOverridesAStatedKey

Under the same block a `conv` row that states `bn_momentum` 7 keeps it and receives `kernel`.

## AMalformedDefaultsBlockIsAnError

A `defaults` that is an array returns `InvalidDescription` with "'defaults'" and "an array". A type
whose default is the number 3 returns `InvalidDescription` with "'defaults' for 'conv'" and
"object". A default that sets `from` returns `InvalidDescription` with that context and "'from'",
and one that sets `type` with "'type'".

## ADefaultsEntryForATypeNoLayerStatesIsAnError

A default for "covn" in a model of `conv` and `relu` rows returns `InvalidDescription` with a
message containing "'defaults'", "'covn'" and "'conv', 'relu'".

## AbsentOutputsPublishTheLastRow

A document of two rows with no `outputs` gets one output: row 1, with an empty port and an empty
name.

## StatedOutputsKeepTheirFields

A document that states three outputs keeps each as written: row 0 alone, row 1 with the port
"boxes", and row 1 with the port "boxes" and the name "predictions".

## AMalformedOutputIsAnError

Seven `outputs` values each return `InvalidDescription`. Row 1 in a one-row model: "'outputs' entry
0", "row 1" and "0 to 0". The key `nme`: "'nme'" and "'name'". A `name` without a `port`: "'name'"
and "'port'". An empty array: "'outputs'" and "empty". The number 3 as an entry: "a whole number".
An empty `port` string: "'outputs' entry 0 'port'" and "empty string". An empty `name` string:
"'outputs' entry 0 'name'" and "empty string".

## AModelWithoutATaskHoldsANullTask

A version 2 document without `task`, and `K_FIRST_VERSION_MODEL`, both parse to a null task.

## ATaskIsKeptWholeWithItsKeysInFileOrder

A task stating `classes`, `type` and `heads` in that order parses to an object with those keys in
that order, the type "anchor_detection", 80 classes and one head.

## AMalformedTaskIsAnError

The parse returns `InvalidDescription` for a task given as an array ("'model.json's 'task'", "an
array"), as null ("'model.json's 'task'", "null"), without a type ("'model.json's 'task'", "no
'type'", "'classes'") and with the type 3 ("'task' 'type'", "a whole number").
