# tests/core/config

The tests of the module `core/config`, one file per header of `modules/core/config/include/`. The suite prefix of a case gives its ctest label.

## test_json_events.cpp

Suites: `Small_JsonEvents`, `Medium_JsonEvents`.

Tests `Config::read_json_text_events` and `Config::read_json_stream_events` on text in memory
(`Small_`) and `Config::read_json_events` on files (`Medium_`). A file case writes its file under the system's temporary directory and
removes it at its end. A local `EventLog` implements `Config::JSONEvents`, keeps
every event as one line of text and can return false at a chosen event.

### EventsArriveInTheOrderOfTheText

A document with an object, an array, two whole numbers, a real, a string, both booleans, a null
and a nested object gives 16 events in the order of the text. Keys arrive as `key` events
before their values.

### AWholeNumberAboveInt64IsAReal

In `[9223372036854775807, 18446744073709551615]` the first entry arrives as
"whole 9223372036854775807" and the second as a real. The read gives four events.

### ADocumentLongerThanTheBufferArrivesWhole

An array of 100 whole numbers, served by a `Config::ChunkedTextBuffer` 16 bytes per refill to
`read_json_stream_events`, whose text is longer than twice that chunk, gives 102 events. The last
number is "whole 99" and the last event is the end of the array.

### AHandlerThatStopsEndsTheReadWithSuccess

A log that returns false at its fourth event receives four events from `{"a": [1, 2, 3]}`, and
the read is ok.

### TextThatIsNoJSONIsRefusedWithItsOffset

Three texts fail with `InvalidFile` and "not valid JSON": a document cut short, which also
names the text's name and "at byte 12", a document with trailing text ("at byte 5") and an
empty text ("at byte").

### AFileThatIsNoJSONIsRefusedByItsPath

A file holding a document cut short fails with `InvalidFile`, its file name, "not valid JSON"
and "at byte 12".

### AnAbsentFileIsRefusedByItsPath

A path with no file fails with `FileNotFound` and a message containing the file name and "could
not open".

## test_json_writer.cpp

Suites: `Small_JsonWriter`.

Tests `Config::write_json`. A depth of 0 writes the whole document on one line. The cases that
read text back parse it with `Config::parse_json`, and a real is compared bit for bit.

### WritesEveryKindOnOneLineInTheOrderOfTheKeys

At depth 0 an object of nine keys is written on one line that ends with a line feed. The keys
keep the order they were stated in, `zebra` before `apple`, an empty object is `{}` and an
empty array is `[]`.

### ExpandsTheFirstTwoLevelsAndKeepsDeeperOnesOnOneLine

At the default depth the root object and the values one level below it are expanded with four
spaces of indent per level. An array of numbers at the second level, each object inside
`layers` and an empty array stay on one line. The whole text is compared.

### EndsEveryLineWithALineFeedAndTheTextWithOne

The text ends with one line feed, the character before it is not a line feed, and the text
holds no carriage return.

### WritesARootScalarAlone

`Value::integer(-3)` is written as "-3" and a line feed.

### SpellsNumbersInTheShortestFormThatReadsBack

`[7, -3, 0, 0.001, 1e-3, 2.5, 1.0, 1e300]` is written as
`[7, -3, 0, 0.001, 0.001, 2.5, 1.0, 1e+300]`.

### AnIntegerReadsBackAsTheSameInteger

Eight integers, among them 9007199254740993 and the largest and the smallest int64, each read
back as `Kind::Int` with the same value.

### ARealReadsBackAsTheSameBits

Nineteen reals, among them -0.0, 0.1 + 0.2, 1e22, the largest and the lowest double, the
smallest normal, the smallest denormal and epsilon, each read back as `Kind::Real` with the
same bits.

### EscapesQuotesBackslashesAndControlCharacters

A string with a quote, a backslash, a solidus, the five short control escapes, the bytes 0x01,
0x1F, 0x7F and a NUL is written with `\"`, `\\`, `\b`, `\f`, `\n`, `\r`, `\t`, `\u0001`,
`\u001f` and `\u0000`. The solidus and 0x7F are written as they are. The text reads back to the
same string.

### WritesUTF8AsItsOwnBytes

A string holding U+011F, U+65E5 and U+1F363 is written between quotes as its own bytes and
reads back to the same string.

### EscapesAKeyAsItEscapesAString

An object whose key holds quotes and a tab is written with `\"` and `\t` in the key, and its
keys read back equal.

### RefusesANumberThatIsNotFinite

A NaN fails with `InvalidDescription` and "not a number". Plus and minus infinity each fail
with "infinite".

### RefusesAStringThatIsNotUTF8

Six byte sequences fail with `InvalidDescription` and "UTF-8" as a string, and with "UTF-8" and
"key 0" as the key of an object: 0xFF, a lone continuation byte, an overlong solidus, a
three-byte form cut short, the surrogate U+D800 and U+110000.

### RefusesAnObjectThatStatesAKeyTwice

An object with the keys `rate`, `units`, `rate` fails with `InvalidDescription`, `'rate'` and
"twice".

### ARefusalNamesTheWayToTheValue

A NaN under `rate` in entry 1 of the array under `layers` fails with a message containing
"key 'layers'", "entry 1", "key 'rate'" and "not a number".

## test_model_config.cpp, the extra inputs

Suite: `Small_ModelConfig`. The three cases below test the `inputs` object of a version 2 model
file and the `from` entry `"inputs.<name>"`; `modules/core/config/README.md` describes both.

### TheInputsObjectListsEachNamedInputInFileOrder

`"inputs": {"lengths": {"shape": [1]}, "options": {"shape": [4, 8], "dtype": "int32"}}` reads as two
`NamedInputSpec`: `lengths`, shape [1], float32 by default, and `options`, shape [4, 8], int32. A
file with no `inputs` key gives an empty list.

### ARowReadsANamedInputByItsFromString

A row with `"from": ["input", "inputs.lengths"]` resolves its first source to `K_MODEL_INPUT` and its
second to `K_NAMED_INPUT` with the name `lengths` and no port. The row after it, which states no
`from`, reads row 0.

### TheInputsObjectAndItsReadersRefuseWhatNoInputCanBe

Each failure is `InvalidDescription` and names the key. A `from` of `inputs.mask` over a model that
names only `lengths` names the row, the string and `'lengths'`; over a model with no `inputs` it names
`(none)`. `inputs` as an array, a name that holds `.` or is empty, an entry that is a number, an entry
with no `shape`, an empty `shape`, a `dtype` of `int64` and a key `fit` of an entry are each refused
with the entry's name; the last lists `'shape'` and `'dtype'` as the keys an entry takes.

## test_model_writer.cpp

Suites: `Small_ModelWriter`, `Medium_ModelWriter`.

Tests `Config::write_model`. Three models are parsed from text in the file. The chain model has
three rows and states neither `from` nor `outputs`. The full model has a `defaults` block, an
attribute of every JSON kind, every form of a `from` entry and every form of an `outputs`
entry. The task model has a `task` with a value of every JSON kind. A round trip parses the
written text and compares the input shape, type and fit, each layer's type, attributes and sources,
the outputs and the task, with a real compared bit for bit. The two example cases locate the
repository through `SA_TEST_FIXTURE_DIR` and report themselves skipped when it is not defined.

### WritesTheInputElementTypeOnlyWhenItIsInt32

The text of a float32 model does not contain "dtype". With `input_dtype` set to int32 the text
contains `"dtype": "int32"` and reads back as int32. With float64 the write fails with
`InvalidDescription` and "float64".

### WritesTheInputFitOnlyWhenOneIsStated

The text of a model with no fit does not contain `"fit"`. With `input_fit` set to "resize" the
text contains `"fit": "resize"` and reads back as "resize".

### WritesTheInputNormaliseOnlyWhenOneIsStated

The text of a model with no normalisation does not contain `"normalise"`. With a `bgr` one of scale
0.5, mean (0.25, 0.5, 0.75) and std (2, 4, 8) the text contains it and reads back to an equal model.

### RoundTripsTheMNISTExample

The model loaded from `applications/examples/mnist_cnn/model.json` round-trips.

### RoundTripsTheYOLO26Example

The model loaded from `applications/examples/yolo26/model.json` round-trips.

### RoundTripsEveryAttributeKindAndEveryFormOfFromAndOutputs

The full model round-trips.

### WritesTheSameTextFromWhatItWrote

The text written from the full model, parsed and written again, equals the first text.

### LeavesOutTheFromAndTheOutputsTheParserFillsIn

The chain model is written as `format_version`, `input` and three rows that hold a `type` and
their attributes, with no `from` and no `outputs`. The whole text is compared.

### WritesTypeThenFromThenTheAttributesAndTheOutputsLast

A model whose rows state `type` after their attributes is written with `type` first, then
`from`, then the attributes, and with `outputs` after `layers`. The whole text is compared.

### WritesADefaultIntoEveryRowAndNoDefaultsBlock

The text of the full model has no `defaults` key. Its first `conv` row carries `bn_epsilon`
0.001 and `bn_momentum` 0.03 after its own keys, and the `leaky_relu` row carries `slope`
0.001.

### RoundTripsTheDecisionModelExample

The model loaded from `applications/examples/decision_model/model.json`, which has four extra
inputs, round-trips.

### RoundTripsTheNamedInputsAndTheRowsThatReadThem

A model with `lengths` and `options` as extra inputs and two rows that read `inputs.lengths` and
`inputs.options` writes both strings, and reads back with equal inputs and equal sources.

### WritesNoInputsKeyForAModelWithNoNamedInput

The text of the chain model holds no `"inputs"`.

### RefusesANamedInputAModelFileCannotState

Each write fails with `InvalidDescription`: an input named `a.b` ("'a.b'" and "'.'"), an input with no
name ("empty"), an input of float64 ("'options'" and "float64"), a named source that states a port
("layer 0" and "no port") and a named source with no name ("layer 0").

### RoundTripsAPortOfTheModelInputAtRowZero

The chain model whose row 0 reads the port `image` of `K_MODEL_INPUT` round-trips.

### AnEmptyOutputsListReadsBackAsTheLastRowPublishedWhole

With `outputs` cleared the text has no `outputs` key and reads back with one output: node 2,
with an empty port and an empty name.

### RefusesAModelWithoutLayers

A model with no layers fails with `InvalidDescription` and "no layers".

### RefusesAnInputShapeAModelFileCannotState

An empty input shape fails with "input shape" and "no extents". A shape whose first extent is
the largest int64 and whose second is 2 fails with "input shape" and "extent 1".

### RefusesAttributesThatAreNotAnObject

Null attributes on row 1 fail with `InvalidDescription`, "layer 1", `'relu'` and "null".

### RefusesAnAttributeNamedAsARowKey

An attribute named `type` on row 1 fails with "layer 1" and `'type'`. An attribute named `from`
on row 2 fails with "layer 2" and `'from'`.

### RefusesARowThatReadsNothingOrARowNotAboveIt

Row 1 with no source fails with "layer 1" and "reads nothing". Row 1 reading row 1, row 0
reading row 2 and row 2 reading row -2 each fail with the layer, the row and "not above".

### RefusesAPortOfTheModelInputBelowRowZero

Row 2 reading the port `image` of `K_MODEL_INPUT` fails with `InvalidDescription`, "layer 2",
`'image'` and "row 0".

### RefusesAnOutputAModelFileCannotState

An output at row 3 of three fails with "output 0", "row 3" and "0 to 2". A second output at
row -1 fails with "output 1" and "row -1". A named output without a port fails with "output
0", `'predictions'` and "without a port".

### ForwardsTheRefusalOfAnAttributeJSONCannotSpell

An infinite `rate` on row 2 fails with `InvalidDescription` and a message containing "key
'layers'", "entry 2", "key 'rate'" and "infinite".

### RoundTripsATaskOfEveryValueKind

The task model, whose `task` is an object, round-trips.

### WritesTheTaskAfterTheOutputsWithItsKeysInOrder

In the text of the task model the `outputs` key comes before the `task` key. The task reads
back with the keys `type`, `classes`, `anchors`, `heads`, `suppression`, in that order.

### LeavesOutANullTaskAndReadsItBackNull

The chain model has a null task, its text has no `task` key, and the task reads back null.

### RefusesATaskThatIsNotAnObjectWithAStringType

Four tasks fail with `InvalidDescription` and "task": an array ("an array", "object"), an
object without `type` ("no 'type'"), a `type` of 3 ("'type'", "a whole number") and a `type`
of "" ("'type'", "empty string").

## test_section_reader.cpp

Suites: `Small_SectionReader`.

Tests `Config::SectionReader` and the free readers of
`modules/core/config/include/SushiAI/config/section_reader.hpp`. The reader of every case is
named "schedule" and the accepted keys are `type`, `base_rate` and `steps`.

### NamesAMemberAndAnEntry

`member_of("schedule", "steps")` is "schedule 'steps'" and `entry_of` of that with 2 is "schedule
'steps' entry 2". `SectionReader::member("type")` is "schedule 'type'".

### AListOfKeysIsQuotedInOrder

`list_quoted` of the three keys is "'type', 'base_rate', 'steps'".

### AnEmptyListOfKeysIsQuotedToTheEmptyString

`list_quoted` of an empty span is "".

### CheckObjectRefusesAnotherKind

`check_object` is ok for `{}`. For a string it fails with `InvalidDescription` and "schedule
must be an object, but it is a string".

### CheckKeysNamesTheKeyAndListsWhatIsAccepted

`check_keys` is ok for a section with `steps` and `type`. For a section with `gamma` it fails
with "schedule does not accept 'gamma'" and the accepted keys "'type', 'base_rate', 'steps'".

### CheckTypeAcceptsAnAbsentKeyAndTheSameType

`check_type("type", "step", "a step schedule")` is ok when `type` is absent and when it is
"step".

### CheckTypeRefusesAnotherTypeAndAnotherKind

`check_type("type", "step", "a step schedule")` for "cosine" fails with "schedule 'type' is 'cosine'; a step schedule states
'step'", and for 3 with "schedule 'type' must be a string, but it is a whole number".

### FindReturnsTheMemberOrNamesTheAbsentKey

Over `{"base_rate": 0.5}`, `has` is true for `base_rate` and false for `steps`. `find` returns
a `Kind::Real` member for `base_rate` and fails for `steps` with "schedule has no 'steps'".

### FindOfChecksTheKind

Over `{"steps": 3}`, `find_of("steps", Kind::Int)` is ok. Asked for `Kind::Array` it fails with
"schedule 'steps' must be an array, but it is a whole number", and for the absent `type` with
"schedule has no 'type'".

### TheNumberReadersCheckTheKind

`read_real` returns 7.0 for the whole number 7 and 0.25 for the real 0.25, and `read_whole`
returns 7 for 7. `read_real` of a string fails with "rate must be a number, but it is a
string", and `read_whole` of 0.25 with "count must be a whole number, but it is a number".

### ReadFloat32RefusesWhatFloat32CannotHold

`read_float32` returns 0.5f for 0.5. For 1e39 it fails with `InvalidDescription`, "scale is"
and "which float32 does not hold as a finite value", and for a string with "scale must be a
number, but it is a string".

### Small_Float32Value, StatesTheShortestDecimalOfTheFloat

For each of 0.7f, 0.1f, -0.5f, 0.0f, 1e-7f and the largest float32, `float32_value` builds a
real equal to the double of the shortest decimal that reads back as the float (0.7f gives 0.7,
not 0.699999988079071).

### Small_Float32Value, ReadsBackAsTheSameFloat

For the same six floats, `read_float32` of `float32_value(x)` returns `x`.

### TheStringAndArrayReadersCheckTheKind

`read_string` returns "step" for a string and `read_array` returns three entries for
`[1, 2, 3]`. `read_string` of an array fails with "type must be a string, but it is an array",
and `read_array` of a string with "steps must be an array, but it is a string".

## test_train_config.cpp

Suites: `Small_TrainConfig`, `Medium_TrainConfig`. The two cases that write or load a file,
`ResolvesRelativePathsAgainstTheConfigsOwnDirectory` and `LoadingAnAbsentFileNamesThePath`, are
medium; the others parse text.

Tests `Config::parse_train`, `Config::check_start` and `Config::read_run_seed`. Most cases
parse a file that states `sushiai_train`, `model`, `objective`, `data` and an `sgd` optimizer,
followed by the members the case adds. Four cases parse a file whose `data` block the case
supplies, and three read the `root` of a data block against a base.

### ParsesATrainDocumentIntoItsFourTypedBlocks

`K_GOOD_TRAIN` parses to the objective type "cross_entropy", the data type "rings", the
optimizer type "adamw" and 3 epochs. The optimizer attributes hold no `type` and a
`learning_rate` of 0.003, and the data attributes hold a `batch_size` of 8.

### Medium_TrainConfig.ResolvesRelativePathsAgainstTheConfigsOwnDirectory

`load_train` of a `train.json` written under the system's temporary directory gives a model
path of `model.json` and a checkpoint of `out/model.sushi`, both under that directory. A relative path
resolves against the file's own directory and not against that of the process, which only a file on
disk can show.

### LeavesAnAbsolutePathAlone

An absolute `model` path is kept when the document is parsed against another base. The test spells it
with `generic_string()`, whose '/' JSON does not need to escape.

### EpochsDefaultsToOne, ANonPositiveEpochsIsRefused

A train document without `epochs` parses to 1 epoch and an empty checkpoint path. `epochs` 0
returns `InvalidDescription` with a message holding "'epochs'" and "positive".

### AnUnknownTopLevelTrainKeyIsAnError

The key `epochz` returns `InvalidDescription` with a message holding "'epochz'" and "'epochs'".

### AMissingTrainBlockNamesIt

A train document without `data` returns `InvalidDescription` with a message holding "'data'".

### ATypedBlockThatIsNotAnObjectIsAnError

An `objective` given as a string returns `InvalidDescription` with a message holding "'objective'" and "a string".

### AFutureTrainVersionIsAnError

`sushiai_train` 10 returns `InvalidFile` with a message holding "version 10" and "version 9".

### ParsesAnEvalDocument

`parse_data` of a `sushiai_data` 1 document gives the data type "rings", a `batch_size` of
512 and a `seed` of 3735928575.

### AnEvalDocumentCarriesNoModelBlock

A `sushiai_data` document that states `model` returns `InvalidDescription` with a message holding
"'model'" and "'data'": the architecture is a separate file that inference is handed separately.

### Medium_TrainConfig.LoadingAnAbsentFileNamesThePath

`load_train("no/such/train.json")` returns `FileNotFound` with a message holding that path.

### AFileWithoutAScheduleHoldsTheNullValue

Without a `schedule` member, `spec.schedule` is null, the optimizer type is "sgd" and `epochs`
is 1.

### TheScheduleIsCarriedAsTheFileStatesIt

A `schedule` object with `type`, `base_rate` and a key named `unread_here` is kept as an object
of three keys. Its `type` is "step", its `base_rate` is a real and it has `unread_here`.

### AScheduleOfAnotherKindIsCarriedUnchecked

A `schedule` that is the string "later" parses, and `spec.schedule` has the kind `String`.

### AKeyBesideTheScheduleIsStillRefused

A member named `schedules` returns `InvalidDescription` naming `'schedules'`.

### AFileWithoutWeightsHoldsAnEmptyPath

Without a `weights` member, `spec.weights` is empty.

### TheWeightsPathResolvesAgainstTheFile

Parsed with the directory `runs`, `"weights": "start.sushi"` gives `runs/start.sushi` and the
model path is `runs/model.json`.

### WeightsThatAreNoStringAreRefused

`"weights": 3` returns `InvalidDescription` naming `'weights'`.

### TheResumePathResolvesAgainstTheFile

Without a `resume` member the path is empty. Parsed with the directory `runs`,
`"resume": "last.sushi"` gives `runs/last.sushi` and leaves `weights` empty.

### AResumeThatIsNoStringIsRefused

`"resume": true` returns `InvalidDescription` naming `'resume'`.

### WeightsAndResumeTogetherAreRefused

`check_start` is ok for a file with neither member, with `weights` alone and with `resume`
alone. With both it fails with `InvalidDescription` and a message naming `'train.json'`,
`'weights'` and `'resume'`.

### TheSeedIsZeroUnlessTheFileStatesOne

Without a `seed` member `spec.seed` is 0 and `read_run_seed` returns 0. With
`"seed": 20261011` both are 20261011.

### ASeedThatIsNoIntegerIsRefused

The seeds "seven" and 0.5 each raise an error naming `'seed'`.

### ANegativeSeedIsRefused

A file with `"seed": -3` parses, and `read_run_seed` fails with `InvalidDescription` and a
message containing `'train.json'`, `'seed'` and "-3".

### ARunIsDeterministicUnlessTheFileSaysOtherwise

A version 3 file without the `deterministic` key parses with `spec.deterministic` true.

### TheDeterministicKeyReadsBackAsStated

A version 3 file with `"deterministic": false` parses with `spec.deterministic` false, and one
with `true` parses with it true.

### ADeterministicKeyThatIsNoBooleanNamesTheKey

`"deterministic": 1` returns `InvalidDescription` naming `'deterministic'`.

### ADeterministicKeyInAVersionTwoFileIsRefused

A version 2 file that states `deterministic` is refused as an unknown key, naming
`'deterministic'`.

### ADataBlockWithAReaderTakesTheReaderType

A `data` block with `reader`, `task` and `root` and no `type` gets the type
`Config::K_READER_DATA_TYPE`. Its attributes keep all three keys and `reader` is "yolo_txt".

### ATypedDataBlockKeepsItsType

A `data` block with `"type": "mnist"` and `directory` gets the type "mnist". Its attributes
hold `directory` and no `type`.

### ATypeBesideAReaderStaysATypedBlock

A `data` block with `"type": "mnist"` and `reader` gets the type "mnist" and its attributes
still hold `reader`.

### ADataBlockWithNeitherKeyIsRefused

A `data` block with only `root` returns `InvalidDescription` naming `'type'`.

### ADataRootResolvesAgainstTheDocumentsDirectory

A reader block whose `root` is `datasets/coco128`, parsed with the base `examples/yolo`, holds
`examples/yolo/datasets/coco128`.

### AnAbsoluteDataRootIsKeptAsStated

`parse_data` with a base keeps an absolute `root` as the file states it.

### AnEmptyBaseKeepsARelativeDataRoot

`parse_data` with an empty base keeps the relative `root` `datasets/coco128`.

### AFileWithoutWorkSharingLeavesSharingOff

A version 6 file without the `work_sharing` key parses with `spec.work_sharing` `Off`.

### WorkSharingTimeReadsAsTime

`"work_sharing": "time"` reads as `WorkSharing::Time`.

### WorkSharingEnergyReadsAsEnergy

`"work_sharing": "energy"` reads as `WorkSharing::Energy`.

### WorkSharingOffReadsAsOff

`"work_sharing": "off"` reads as `WorkSharing::Off`.

### AnUnknownWorkSharingIsRefused

`"work_sharing": "fastest"` returns `InvalidDescription` naming `'work_sharing'` and `'fastest'`.

### AVersionFiveFileRefusesWorkSharing

A version 5 file that states `work_sharing` returns `InvalidDescription` naming the key.

### AFileWithoutReplayLetsAStepReplay

A version 8 file without the `replay` key parses with `spec.replay` true.

### AReplayTurnedOffReadsAsFalse

`"replay": false` reads as false.

### AReplayThatIsNoBooleanIsRefused

`"replay": "off"` returns `InvalidDescription` naming `'replay'`.

### AVersionSevenFileRefusesReplay

A version 7 file that states `replay` returns `InvalidDescription` naming the key.

### AFileWithoutAProductPrecisionKeepsEveryBit

A version 9 file without `product_precision` reads as `Float32`.

### ATensorFloatFileReadsAsRoundedFactors

`"product_precision": "tensor_float32"` reads as `TensorFloat32`.

### AnUnknownProductPrecisionIsRefused

`"product_precision": "tf32"` returns `InvalidDescription` naming the key and the spelling.

### AVersionEightFileRefusesAProductPrecision

A version 8 file that states `product_precision` returns `InvalidDescription` naming the key.

### ADeviceSplitIsRefusedNamingWorkSharing

A file that states `device_split` returns `Unsupported` naming `'device_split'` and
`work_sharing`.

### AFileWithoutTheGraphKeysHoldsNullValues

A version 7 file without `precision`, `fusion` and `rematerialise` parses, and the three members
of the spec are null.

### AVersionSevenFileCarriesTheGraphKeysUnread

A version 7 file states `precision` as an object, `fusion` as `false` and `rematerialise` as
`"off"`. The spec holds an object with both of its keys, a boolean and a string: the parser
checks none of them.

### AVersionSevenFileCarriesTheParameterGroupsUnread

A version 7 file states `parameter_groups` as an object of the type `llrd`. The spec holds that
object with its `decay` key: the parser checks none of it.

### AFileWithoutParameterGroupsHoldsANullValue

A version 7 file without `parameter_groups` parses, and the member of the spec is null.

### AVersionSevenFileStatesItsAccumulationSteps

A version 7 file states `grad_accum_steps` as 4, and the spec holds 4.

### AFileWithoutAccumulationStepsReadsOneBatchPerUpdate

A version 7 file without `grad_accum_steps` parses, and the spec holds 1.

### ZeroAccumulationStepsAreRefused

`"grad_accum_steps": 0` returns `InvalidDescription` with "'grad_accum_steps' must be positive"
and "it is 0".

### AccumulationStepsThatAreNoWholeNumberAreRefused

`"grad_accum_steps": 2.5` returns `InvalidDescription` naming the key.

### AVersionSevenFileHoldsItsAverageUnread, AFileWithoutAnAverageHoldsANullValue

A version 7 file that states `ema` as an object with a key no reader knows parses, and the spec
holds the object with that key: this module reads none of it. A file without the key holds null.

### TheFileOfTheAveragedWeightsIsResolvedLikeTheCheckpoint

A file that states `checkpoint` as `out/model.sushi` and `averaged_weights` as
`out/averaged.sushi` reads an `averaged_weights` named `averaged.sushi` in the folder of the
checkpoint: both are resolved against the same folder.

### AFileWithoutAveragedWeightsNamesNoFileForThem, AveragedWeightsWithoutAnEmaKeyAreLeftToTheRun

A file with `ema` and no `averaged_weights` holds an empty path. `averaged_weights` without `ema` is
read and its path held: a schedule-free optimizer averages the weights itself, so only the run can
refuse the key.

### AFileWithoutValidationHoldsNone, AValidationObjectReadsItsDataBlockAndItsDefaults

A file without `validation` holds an empty optional. `{"data": {"type": "synthetic"}}` gives a data
block of that type, an interval of 1 epoch and the trained weights.

### AValidationObjectReadsItsIntervalAndItsWeights

`"every_epochs": 3` and `"use_ema": true`, in a file with `ema`, read back as stated.

### AValidationThatIsNoObjectIsRefused, AValidationWithoutADataBlockIsRefused

A string in place of the object, and an object with no `data`, are `InvalidDescription` naming
`'validation'`.

### AValidationRefusesAKeyItDoesNotKnow, AValidationEveryZeroEpochsIsRefused

The key `every` and an `every_epochs` of 0 are `InvalidDescription`; the second names the key and
says it must be positive.

### AValidationOfAveragedWeightsWithoutAnAverageIsRefused

`"use_ema": true` in a file with no `ema` is `InvalidDescription` naming `'use_ema'` and
"no 'ema'".

### AVersionSevenFileHoldsTheLifecycleKeysUnread, AFileWithoutTheLifecycleKeysHoldsNullValues

`early_stopping`, `checkpoint_policy`, `spike_guard` and `metric_sinks` each keep a member the
parser does not know, which shows it does not read them; `layers/train` does. A file without the
four holds a null value for each.

### AFileWithoutSaveOnSignalDoesNotAskForIt, SaveOnSignalBesideACheckpointIsReadAsStated

`TrainSpec::save_on_signal` is false in a file without the key and true in one that states
`"save_on_signal": true` beside a `checkpoint`.

### SaveOnSignalWithoutACheckpointIsRefused, AFalseSaveOnSignalNeedsNoCheckpoint

`"save_on_signal": true` in a file with no `checkpoint` is `InvalidDescription` naming
`'save_on_signal'` and "no 'checkpoint'": an interrupted run has no file to be written to. A
false value asks for nothing and is read without a checkpoint.

### ASaveOnSignalThatIsNoBooleanIsRefused

`"save_on_signal": "yes"` is `InvalidDescription` naming the key.

### Small_TrainConfigGraphKeys, AVersionSixFileRefusesTheKey

One row per key of version 7: `precision`, `fusion`, `rematerialise`, `parameter_groups`,
`grad_accum_steps`, `ema`, `averaged_weights`, `validation`, `early_stopping`,
`checkpoint_policy`, `spike_guard`, `metric_sinks`, `save_on_signal`. A version 6 file that
states it returns `InvalidDescription` naming the key.

### TheFreshWeightPatternsAreReadInOrder, FreshWeightsWithoutWeightsOrEmptyPatternsAreRefused

A version 7 file with `weights` keeps its `fresh_weights` patterns in order. Without `weights`, or
with an empty pattern, the file is `InvalidDescription`.

### AnOlderFileRefusesFreshWeights

A version 1 file that states `fresh_weights` is refused as an unknown key.

## test_value.cpp and test_model_config.cpp

The tree a JSON text parses to is in [`test_value.md`](test_value.md), and the model document, apart
from its extra inputs, in [`test_model_config.md`](test_model_config.md).

## test_input_normalise.cpp and test_data_normalise.cpp

The `normalise` object of a model's input and its hand-over to a data block, in
[`test_input_normalise.md`](test_input_normalise.md) and [`test_data_normalise.md`](test_data_normalise.md); the fit and the normalisation together are in [`test_data_adapt.md`](test_data_adapt.md).
