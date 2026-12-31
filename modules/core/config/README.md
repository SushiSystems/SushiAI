# config

## Owns

The configuration documents. `Value` is the dynamically typed value that a JSON document parses
into, and `parse_json` and `parse_json_file` build it. The model document parses into
`ModelSpec` and its `LayerSpec` rows, and the training and data documents parse into `TrainSpec`
and `DataSpec`. `ModelSpec::input_dtype` holds the optional `dtype` of the `input` object:
`float32` when the key is absent, or `int32` for a model whose first row reads indices; any
other text is refused with the two names. `ModelSpec::input_fit` holds the optional `fit` of the
`input` object: `K_FIT_RESIZE`, `K_FIT_LETTERBOX` or `K_FIT_DARKNET_LETTERBOX`, empty when the key
is absent, and any other text is refused with the three names. `fit_data_to_model` hands that fit to a data block that
states none, keeps a block that states the same, and returns `InvalidDescription` naming both
for a block that states another. `ModelSpec::input_normalise` holds the optional `normalise` object of the
`input`: `InputNormalise`, with a channel order (`rgb` or `bgr`), a `scale` above 0 that defaults to
1/255, and a `mean` and a `std` of three numbers each, `std` entries above 0. `parse_input_normalise`
reads and validates it and refuses an unknown key by name; `input_normalise_value` builds the object
back, and `write_model` writes it when the model states one. `normalise_data_to_model` hands it to a
data block the way `fit_data_to_model` hands the fit; `adapt_data_to_model` does both, fit first. `ModelSpec::inputs` holds the optional `inputs`
object of a model file: one `NamedInputSpec` for each key, in file order, with a `shape` of one
sample and a `dtype` that is `float32` when absent or `int32`. The primary `input` stays the input
of the model; a named input is one more value a row may read, by the `from` entry `"inputs.<name>"`,
which resolves to a `SourceSpec` of node `K_NAMED_INPUT` and the name in `SourceSpec::input`. The
parser refuses a name that is empty or holds `.`, an entry that is no object or has no `shape`, a key
of an entry other than `shape` and `dtype`, and a `from` that names an input the object does not;
each refusal names the entry or the string. `ModelSpec::task` holds the `task` object of a model file as a `Value`: the
module checks that it is an object with a string `type` and reads nothing else in it, so it
names no task type. `TrainSpec::schedule` holds the `schedule` object of a training file the same
way, null when the file has none; this module checks nothing in it, and `Optim::read_rate_schedule`
reads it. `TrainSpec::weights` holds the `weights` path of a training file, resolved against the
file's directory as `model` and `checkpoint` are, and empty when the file has none. A relative
`root` or `directory` of the `data` block resolves against the same directory, in `parse_train`
and in `parse_data`, whose `base` is the data file's directory under `load_data`; an empty `base`
keeps it as stated.
`parse_data_document` reads the same document and also its `detection` object into a
`DetectionSettings`: a score threshold in [0, 1], a suppression threshold in (0, 1] and a
confidence floor in [0, 1], each an `std::optional` that stays unset when the file omits the key,
and a floor above a stated score threshold is `InvalidDescription`. `parse_data` refuses the key.
`TrainSpec::resume` holds the `resume` path the same way: the checkpoint whose model state and
run state a run goes on from. `check_start` returns `InvalidDescription` for a file that states
both. `TrainSpec::seed` holds the optional integer `seed` of a training file, 0 when the file
has none; a value of another kind is refused by `parse_train` with the key. `read_run_seed`
returns it as the `uint64_t` a training graph takes, or `InvalidDescription` with the file and
the value when it is negative. A `data` block
that spells `reader` and no `type` parses into a `DataSpec` whose type is `K_READER_DATA_TYPE` and
whose attributes are the whole block; any other block needs a `type`, as before.
`write_json` turns a `Value` back into JSON text and `write_model` turns a `ModelSpec`
back into the text of a model file. Each document has a version constant: `K_MODEL_VERSION`, `K_TRAIN_VERSION` or
`K_DATA_VERSION`. `find_entry` looks up a type name in a static registry table, for the modules
that select a row from a file.

## Depends on

The module declares `failure`, `dtype`, `shape`, `seam` as a public dependency. Its JSON parser
comes from `nlohmann_json`,
which the module takes through `EXTERNAL_PRIVATE_INCLUDES`: the module receives the include
directories and definitions of that target, and the target name stays out of the module's link
interface. It declares no other private dependency.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/config/value.hpp` | `Kind`, `kind_name`, `Value` with its static factories `boolean`, `integer`, `real`, `string`, `array` and `object`, and its accessors `as_bool`, `as_int`, `as_real`, `as_string`, `as_array`, `has`, `at`, `at_or`, `keys`, `values`, `reject_unknown_keys`, `without`, `require_version`, `parse_json`, `parse_json_file` |
| `SushiAI/config/json_writer.hpp` | `K_JSON_EXPANDED_DEPTH`, `write_json` |
| `SushiAI/config/data_adapt.hpp` | `adapt_data_to_model` |
| `SushiAI/config/data_fit.hpp` | `fit_data_to_model` |
| `SushiAI/config/data_normalise.hpp` | `normalise_data_to_model` |
| `SushiAI/config/input_normalise.hpp` | `K_CHANNELS_RGB`, `K_CHANNELS_BGR`, `K_NORMALISE_CHANNELS`, `K_DEFAULT_NORMALISE_SCALE`, `ChannelOrder`, `InputNormalise`, `parse_input_normalise`, `input_normalise_value` |
| `SushiAI/config/model_config.hpp` | `K_MODEL_VERSION`, `K_FIT_RESIZE`, `K_FIT_LETTERBOX`, `K_FIT_DARKNET_LETTERBOX`, `K_MODEL_INPUT`, `SourceSpec`, `OutputSpec`, `LayerSpec`, `ModelSpec`, `parse_model`, `load_model` |
| `SushiAI/config/model_writer.hpp` | `write_model` |
| `SushiAI/config/train_config.hpp` | `K_TRAIN_VERSION`, `K_TRAIN_CLUSTER_VERSION`, `K_TRAIN_DETERMINISTIC_VERSION`, `K_TRAIN_CHECKPOINT_EVERY_VERSION`, `K_TRAIN_WORK_SHARING_VERSION`, `K_TRAIN_GRAPH_KEYS_VERSION`, `K_TRAIN_REPLAY_VERSION`, `WorkSharing`, `work_sharing_name`, `K_DATA_VERSION`, `K_READER_DATA_TYPE`, `TrainSpec`, `ValidationSpec`, `CheckpointUnit`, `CheckpointEvery`, `DataSpec`, `DetectionSettings`, `DataDocument`, `parse_train`, `load_train`, `check_start`, `parse_data`, `load_data`, `parse_data_document`, `load_data_document` |
| `SushiAI/config/json_events.hpp` | `K_JSON_EVENT_BUFFER_BYTES`, `JSONEvents`, `read_json_events`, `read_json_stream_events`, `ChunkedTextBuffer`, `read_json_text_events` |
| `SushiAI/config/registry.hpp` | `find_entry` |
| `SushiAI/config/section_reader.hpp` | `KeySpan`, `member_of`, `entry_of`, `list_quoted`, `read_real`, `read_whole`, `read_float32`, `float32_value`, `read_string`, `read_array`, `SectionReader` |

## Training file versions

`parse_train` reads versions 1 to 9 (`K_TRAIN_VERSION`) and writes none itself; the
importer writes `K_TRAIN_VERSION`, which is 9. The `cluster` key is allowed from
`K_TRAIN_CLUSTER_VERSION`, 2, and is an error in a version 1 file. The `deterministic` key is
allowed from `K_TRAIN_DETERMINISTIC_VERSION`, 3, and is an error in an older file. The
`checkpoint_every` key is allowed from `K_TRAIN_CHECKPOINT_EVERY_VERSION`, 4. It is an object with
exactly one member, `epochs` or `batches`, a positive integer, and `TrainSpec::checkpoint_every`
holds it as a `CheckpointUnit` and a count, `None` and 0 when the file has no key. The key needs
the file's `checkpoint` path and is `InvalidDescription` without one.
`TrainSpec::cluster` holds the section as a `Value`, null when the file has none.
The `work_sharing` key is allowed from `K_TRAIN_WORK_SHARING_VERSION`, 6. It is `"off"`,
`"time"` or `"energy"`, and `TrainSpec::work_sharing` holds it as a `WorkSharing`, `Off` when
the file has no key; `work_sharing_name` spells a `WorkSharing` as the file does. The programs
hand it to the engine; see `applications/programs/README.md`, section "Work sharing". A file of
any version that states `device_split` is `Unsupported`, and the message names `work_sharing`.
The `replay` key is allowed from `K_TRAIN_REPLAY_VERSION`, 8. It is a boolean read into
`TrainSpec::replay`, true when the file has no key: whether the runtime may record a step as one
command graph. The programs hand it to the backend; see `applications/programs/README.md`, section
"Replay".
The `product_precision` key is allowed from `K_TRAIN_PRODUCT_PRECISION_VERSION`, 9. It is `"float32"`,
which keeps every bit and holds without the key, or `"tensor_float32"`, which lets a device round each
factor of a float32 matrix product to 11 bits. `TrainSpec::product_precision` holds it as a
`ProductPrecision`, the enumeration of SushiBLAS; `product_precision_name` spells one and
`parse_product_precision` reads a spelling, also that of a flag.
The `precision`, `fusion` and `rematerialise` keys are allowed from
`K_TRAIN_GRAPH_KEYS_VERSION`, 7, and each is an unknown key in an older file.
`TrainSpec::precision`, `fusion` and `rematerialise` hold them as the file states them, null
when the file has none. This module reads none of the three: `Graph::read_precision_section`,
`Graph::read_fusion_section` and `Graph::read_rematerialise_section` do, and
`applications/programs/README.md`, section "Precision, fusion and rematerialisation", says what
a run does with them. The `parameter_groups` key is allowed from the same version and is held
the same way, in `TrainSpec::parameter_groups`; `Train::read_parameter_groups` reads it.
`grad_accum_steps`, of the same version, is a positive whole number this module reads into
`TrainSpec::grad_accum_steps`: the batches one update reads, 1 when the file has no key. The
`ema` key of the same version is held unread in `TrainSpec::ema`; `Optim::read_ema_section` reads
it. `averaged_weights`, of the same version, is the file the averaged weights of the run are
written to: `TrainSpec::averaged_weights` holds it resolved like `checkpoint`, empty when the file
has no key. A run refuses it without `ema` or a schedule-free optimizer.

Five more keys of version 7 describe what a run does behind an epoch. `validation` is an object
this module reads into `TrainSpec::validation`, a `ValidationSpec`, empty when the file has no
key. Its `data` member is a data block read exactly as the file's own `data` is, relative folders
resolved against the file. `every_epochs` is a positive whole number, 1 when unstated: the epochs
between two evaluations. `use_ema`, false when unstated, evaluates the averaged weights and is
refused in a file with no `ema`. Any other member is an unknown key. `early_stopping`,
`checkpoint_policy`, `spike_guard` and `metric_sinks` are held unread in the `TrainSpec` fields
of the same names, null when the file has none; the readers of
`SushiAI/train/lifecycle_sections.hpp` read them, and `modules/layers/train/README.md`, section
"What a run does at the end of an epoch", says what each does.

`save_on_signal` is a boolean read into `TrainSpec::save_on_signal`, false when unstated. True
asks the program to end the run behind the update it is in when the process is interrupted, and
to write `checkpoint` where the run stood, so a file that states it true without `checkpoint`
is refused.

`freeze`, of version 7, is held unread in `TrainSpec::freeze`; `Train::read_freeze_rules` reads
it. `freeze_batchnorm` is a boolean read into `TrainSpec::freeze_batchnorm`, false when unstated,
and a file that states it without `freeze` is refused. `warmup`, of version 7, is held unread in
`TrainSpec::warmup`; `Train::read_warmup_section` reads it. `nominal_batch_size` is a positive
whole number read into `TrainSpec::nominal_batch_size`, 0 when unstated, which scales the weight
decay of a run by its samples per update over that number. `initialization`, of version 7, is held
unread in `TrainSpec::initialization`; `NN::read_init_policy` reads it. `multi_scale`, of version
7, is held unread in `TrainSpec::multi_scale`; `Vision::Training::read_multi_scale_section` reads
it. `adapters`, of version 7, is held unread in `TrainSpec::adapters`;
`Train::read_adapter_plan` reads it. `adapter_checkpoint` is a path resolved like `checkpoint`
into `TrainSpec::adapter_checkpoint`, and a file that states it without `adapters` is refused.
`quantization`, of version 7, is held unread in `TrainSpec::quantization`;
`Train::read_quantization_plan` reads it.
`sam`, of version 7, is held unread in `TrainSpec::sam`; `Optim::read_sharpness_section` reads it.
`fresh_weights`, of version 7, is an array of non-empty name patterns read into
`TrainSpec::fresh_weights`; a file that states it without `weights` is refused.

`teacher`, of version 7, is an object read into `TrainSpec::teacher`, a `TeacherSpec`. It names
either a frozen `model` with its `weights`, or `"averaged": true`, the model itself under its
"ema" average, which needs `ema`. `outputs` maps each batch role to the teacher output that fills
it; without it, the teacher's only output fills "teacher_logits".

| Version | The reader | Differs from version 9 |
| --- | --- | --- |
| 9 | reads | The current one |
| 8 | reads | `product_precision` is an unknown key |
| 7 | reads | `replay` is an unknown key as well |
| 6 | reads | `adapters`, `adapter_checkpoint`, `initialization`, `freeze`, `freeze_batchnorm`, `warmup`, `nominal_batch_size`, `multi_scale`, `precision`, `fusion`, `rematerialise`, `parameter_groups`, `grad_accum_steps`, `ema`, `averaged_weights`, `validation`, `early_stopping`, `checkpoint_policy`, `spike_guard`, `metric_sinks`, `save_on_signal`, `teacher`, `quantization`, `sam` and `fresh_weights` are unknown keys as well |
| 5 and 4 | reads | `work_sharing` is an unknown key as well |
| 3 | reads | `checkpoint_every` is an unknown key as well |
| 2 | reads | `deterministic` is an unknown key as well |
| 1 | reads | `cluster` is an unknown key as well |
| 9 and above | rejects with `InvalidFile`, naming both versions | |
`TrainSpec::deterministic` is `true` when the file does not state the key, and the importer
writes none. A key that asks for an unordered path is refused while it is `true`, naming the
key; no such key exists today, so nothing is refused yet. `TrainSpec::base` is the directory relative
paths resolve against.

## Reading a document as events

`parse_json_file` holds the text, the parser's document and the `Value` tree at once, which
is right for a configuration file and too much for a file of hundreds of megabytes.
`read_json_events(path, handler, buffer_bytes)` builds none of the three. It streams the file through a
buffer of `K_JSON_EVENT_BUFFER_BYTES`, 64 KiB, unless the caller passes a `buffer_bytes`, and calls one method of the `JSONEvents` handler
per token: `begin_object`, `end_object`, `begin_array`, `end_array`, `key`, `null`, `boolean`,
`whole`, `real` and `string`. A key and a string are views that last for the call. A whole
number above the largest `std::int64_t` arrives as `real`.

Every event returns whether the read goes on. An event that returns false ends the read, and
`read_json_events` returns success: the handler chose to stop and keeps its own reason.

`read_json_stream_events(in, name, handler)` reads the same events from any open `std::istream`, and
`ChunkedTextBuffer(text, chunk_bytes)` is its in-memory source: a stream buffer that serves a text a
few bytes per refill, as a file buffer does, so a document longer than the chunk is read with no
file.

`read_json_text_events(text, name, handler)` hands the events of a document already in memory,
for a reader that takes its bytes from elsewhere than a path. `name` stands for the path in its
messages. It fails as the table below says, except that it has no file to open or read.

| Status | When |
| --- | --- |
| `FileNotFound` | The file cannot be opened |
| `InvalidFile` | The text is no JSON document; the message is `'<path>' is not valid JSON at byte <N>: <the parser's text>`, where N counts the bytes read when the error was met, the end of the input included |
| `InvalidFile` | A read fails |
| `OutOfMemory` and the other codes of `Detail::guard` | The handler throws |

The parser is the SAX interface of `nlohmann_json`, 3.12.0 as installed; its types stay in
`source/json_events.cpp`. `Vision::Datasets::read_coco_json` reads through it.
`tests/core/config/test_json_events.cpp` covers the order of the events, a document longer than the buffer,
a handler that stops and each refusal.

## Reading a document

Every read of a document returns a status. `Value::as_bool`, `as_int`, `as_real`, `as_string`,
`as_array` and `at` return a `Result`, `reject_unknown_keys` and `require_version` return a
`Status`, and `parse_json`, `parse_json_file`, `parse_model`, `load_model`, `parse_train`,
`load_train`, `parse_data`, `load_data`, `parse_data_document`, `load_data_document` and
`find_entry` return a `Result`. A kind that does not fit
and a key that is absent are `InvalidDescription`. A text that is no JSON, a version this build
does not read and a missing version key are `InvalidFile`; a file that cannot be opened is
`FileNotFound`. `Value::object` holds a precondition: the two vectors have one length, and it
stops the process otherwise.

`section_reader.hpp` holds the reads of one object once. `SectionReader(section, where)`
binds an object and the name a refusal gives it; `member_of` and `entry_of` build the names of
a key and of a list entry from it. `read_optional(key, value)` leaves a `bool`, a number or a
whole number or a string as it was when the section does not state the key, and refuses another
kind. `read_required` refuses an absent key, `read_count` takes zero or more and `read_positive`
above zero.

| Call | Refusal, `InvalidDescription` |
| --- | --- |
| `check_object()` | `<where> must be an object, but it is <kind>` |
| `check_keys(allowed)` | `<where> does not accept '<key>'; it accepts <list>` |
| `check_type(key, expected, what)` | `<where> '<key>' is '<stated>'; <what> states '<expected>'`; an absent key passes |
| `find(key)`, `require(key)` | `<where> has no '<key>', a required key that is absent` |
| `find_of(key, kind)` | `<where> '<key>' must be <kind>, but it is <kind found>` |
| `read_real`, `read_whole`, `read_string`, `read_array` | `<where> must be a number`, `a whole number`, `a string`, `an array`, `but it is <kind>` |
| `read_float32` | As `read_real`, or `<where> is <value>, which float32 does not hold as a finite value` |
| `read_count`, `read_positive` | `<where> '<key>' must be zero or more, but it is <value>`, or `must be positive` |

`float32_value(x)` is the writing half of `read_float32`: it builds the real whose JSON text is
the shortest decimal that reads back as the float32 `x`, so a `0.7f` is written `0.7` and not
`0.699999988079071`.

The schedule sections of `core/optim`, the anchor task and the head training section of
`vision/detect`, the `sum` objective of `layers/train` and the sections of
`language/generation` and `language/datasets` read through it.
`tests/core/config/test_section_reader.cpp` pins every text above.

## What the writers write

`write_json` keeps the order of the keys. The first `K_JSON_EXPANDED_DEPTH` levels take one line
per member with four spaces of indent, and a deeper container takes one line. An integer is
written in decimal digits. A real is written in the shortest form that parses back to the same
double, with `.0` added when that form has neither a point nor an exponent. Text is UTF-8 with
line feed line ends. It refuses a number that is not finite, a string or key that is not UTF-8, and an
object that states a key twice.

`write_model` writes `format_version`, `input`, `inputs`, `layers`, `outputs` and `task`, in that
order, leaving out `inputs` for a model with no named input, and each row as `type`, `from`, then its
attributes; a named source is written as `"inputs.<name>"`. `input` carries `dtype` only for an
`int32` input, and a specification of another element type is refused. It writes `task` as the specification holds
it and leaves it out when it is null. It writes no `defaults` block: every attribute is in
its row, because a `ModelSpec` does not record which keys a default supplied. It leaves out a
`from` that reads the row before and an `outputs` that publishes the last row whole, since the
parser fills both in. It refuses a specification that no model file can state.
