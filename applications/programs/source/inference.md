# applications/programs/source/inference.cpp


## Three positional arguments

The data file is one of the three positional arguments. The architecture file describes a
model and carries no data block, so without the data file there would be nothing to run on.
An optional flag that always errors when omitted would misstate what is optional. The flags are
`--profile <profile.json>`, which `train.cpp` takes too and which opens a `ProfileSession` over
the run and marks one `inference.batch` period per batch, `--calibrate <out.sushi>`,
`--training <train.json>`, `--tta <scales>`, `--precision <fp32 | fp16>` and
`--product-precision <float32 | tensor_float32>`, which
the engine is set to before its backend is made; see "Products" in the programs README.

Each batch runs through `EvaluationStep::run_batch`, which feeds the model input from the batch and
each extra input of the model from the batch role of its name. A model with extra inputs runs when
the data supplies those roles; a data block that omits one fails with `InvalidDescription` naming
the input.

The third argument may be one image file (`.jpg`, `.jpeg` or `.png`) in place of the data file.
`image_data_document` then builds a data block with the `image_file` reader, a batch of one and
the model's input size and class count, and the detection report lists the detections and scores
nothing (`Comparison::DetectionsOnly`). The class count comes from the task, or from the last layer that states `classes` (the `detect` row of an anchor-free model); a model with neither refuses the image.

## Forward pass only

The driver traces the forward pass and nothing else: no loss, no backward pass, no
optimizer. Inference minimises nothing, so there is no objective, and asking a configuration
for a loss the driver will not use would be asking for a value with no meaning.

Like `train.cpp`, it names no layer type and no dataset type.

## Calibration

A classifier whose output count is the data's class count is also scored on its probabilities:
the report prints the negative log-likelihood, the expected calibration error and the Brier score
of `train/calibration.hpp` at the temperature the weights carry in the annotation
`calibration.temperature`, or at 1 when they carry none. The output is read as logits, as
cross-entropy training reads it, so a model whose last row is `softmax`, a single output and data
with another class count are reported without calibration. The report holds the logits of every
sample in host memory, four bytes per sample and class.

`--calibrate <out.sushi>` fits the temperature on the data given, prints the three scores at it and
writes a copy of the weights that carries it, through `annotate_checkpoint`; `<out.sushi>` may be
the weights file itself. The data of a calibration run should be a held-out split, not the training
set. The flag is refused for a model with a task and for one the report cannot calibrate, before
a batch is run.

## Quantised inference

`--training <train.json>` reads the `quantization` block of that file and hands
`run_inference_file` two hooks: the fake quantisation is attached before the model is traced, and
the filled state is refused while a scale is zero. The weights file must hold the scales
`sushiai quantize` or a quantised run wrote.

## Augmented views

`--tta 0.83,1,1.17` runs every batch at each scale, plain and mirrored: six forward passes per
batch over steps compiled once each. A detection report merges the views' boxes by weighted box
fusion before it prints and scores them. A classifier report counts top-1 over the averaged
probabilities and prints no calibration line, since averaged probabilities carry no logits to fit
a temperature to; `--calibrate` with `--tta` is refused. `--tta 1` mirrors at the model's own size.

## The report table

What the outputs of a model mean depends on its task, so the driver holds one report and looks
the others up. It builds the model, loads the weights, compiles the forward pass and fills a
`PreparedInference`. A model file without a `task` section is reported as a classifier, by
`report_classes` in `classification_report.cpp`. A model file with a `task` section is reported by the row of `task.type` in an
`InferenceRegistry`. A type with no row is refused with the types that have one.

| `task.type` | Report | Added by |
| --- | --- | --- |
| none | Predicted-class counts, top-1 agreement and calibration | `classification_report.cpp` |
| `anchor_detection` | The detections of every image | `register_vision_domain`, `detection_reports.cpp` |
| `anchor_free_detection` | The detections of every image | `register_vision_domain`, `detection_reports.cpp` |
| `yolox_detection` | The detections of every image | `register_vision_domain`, `detection_reports.cpp` |
| `next_token_generation` | A prompt and its continuation | `register_language_domain`, `domains_language.cpp` |

The `anchor_detection` row reads the section with `read_anchor_task`, binds each head to the
output it names and passes the classes above the confidence floor to `select_nms_detections` under the
criterion of the section. The step itself decodes the boxes and the scores: each detection row of the
table names a `make_stage`, and `prepare_inference` traces the model with that stage
([vision/inference](../../../modules/vision/inference/README.md)). It prints one line per detection:
the class, the score and the box as `x1 y1 x2 y2`. A dataset that publishes the `fit` role, as
a detection dataset does, gives the size of each source file and how it sat in the input, and the
box is printed in pixels of that source image, through `Imaging::box_in_source`; the header line
says so. A dataset without the role prints pixels of the network input, the image fitted as the
model's `fit` says. The precision below is always computed in pixels of the input. A detection is
printed when its score is above 0.25, and a box is suppressed above a measure of 0.45; the data
file's `detection` object changes both.

When the data carries a `boxes` role, the row then prints the mean average precision at IoU 0.5
over the split: `truth_from_roles` reads the labels of each batch, `add_batch` feeds them with the
detections to an `AveragePrecision`, and the last line gives `map50`, the box count and the image
count. The metric reads the detections above the confidence floor, 0.001 unless the data file
states another, and not only those above the score threshold: the suppression runs once at the
floor and the printout keeps the rows above the score threshold, which is the same set because a
box is suppressed only by a box of higher score. Truth and detections are both in pixels of the
network input, so the number does not depend on the size of the file on disk. Data without a
`boxes` role prints a line saying the mean was not computed.

The data file may carry a `detection` object next to `data`, read by `load_data_document`. Each
key is optional and an absent one keeps the default of the report; the object is refused in a
training file.

| Key | Range | Default | Sets |
| --- | --- | --- | --- |
| `score_threshold` | [0, 1] | 0.25 | The score a detection must exceed to be printed |
| `suppression_threshold` | (0, 1] | 0.45 | The measure above which the lower-scoring box goes |
| `confidence_floor` | [0, 1] | 0.001 | The score a detection must exceed to count for the precision |

A floor above the score threshold, stated or implied by the defaults, is refused.

The `anchor_free_detection` row reads the section with `read_free_task`; its stage takes the levels,
strides, reg_max, class count and port names from `derive_free_model_facts` over the shapes the model
publishes, and the section states none of them. Every anchor whose best class passes the confidence
floor gives a centre-size box in input pixels under that class. `select_nms_detections` suppresses them, class-aware, at the section's
`suppression_threshold`, and the printout keeps the rows above its `score_threshold`. The
printing and the mean average precision are those of the `anchor_detection` row.

An end-to-end head, such as that of yolo26, runs its one-to-one copy alone: the graph is traced with
`GraphOptions::omit_training_results`, so the one-to-many copy costs nothing. Every class of an anchor
that passes the floor gives a row, `select_top_detections` keeps the best 300 of an image, and the
`suppression_threshold` is not read.

One image file as the third argument works as for the other detection rows; the class count
then comes from the `classes` of the `detect` row. The anchor-free row prints boxes in pixels of
the network input, because it does not read the `fit` role.

The `yolox_detection` row reads the section with `read_yolox_task` and finds the head by the port
names of `yolox_head_contract.hpp`: the model publishes `level<l>.classes`, `level<l>.boxes` and
`level<l>.objectness` for every level, as outputs of the same names, and a count that is not three
per level is refused. The stride of a level is the input height over the height of its grid, which
must divide both sides alike; the class count is the channel count of `level0.classes`. The stage
decodes the centre as `(cell + offset) *
stride` and the size as `exp(raw) * stride`, scores each class as the sigmoid of the objectness
times the sigmoid of the class logit, and keeps the best class of a cell. The row suppresses class by
class at the `suppression` object of the section, 0.65 IoU by default. The `detection` object of the data file overrides the score
threshold and the suppression threshold, and the confidence floor works as in the rows above: the
suppression runs at the floor and the printout cuts at the score threshold. The printing, the fit
back to source pixels and the mean average precision are those of the `anchor_detection` row. One
image file as the third argument works as for the other detection rows, so a MOT17 frame is one
image and the command takes no further argument; the class count then comes from the `classes` of
the `decoupled_head` row, because the section states none.

The `next_token_generation` row reads the section with `read_generation_task`. The prompt
reaches it as the data: `eval.json` holds a `prompt` data block, whose `text` the dataset
encodes with the vocabulary file it names, and the row reads batch 0 and the `prompt_length`
role of it. The command takes a data file for every model, and a prompt is the data of a
generation, so no key was added to the parser of `modules/core/config`.

```json
{ "sushiai_data": 1,
  "data": { "type": "prompt", "text": "Once upon a time", "vocabulary": "vocab.savb",
            "window": 256 } }
```

The row refuses a `window` that is not the model's input shape, a model that publishes more
than one output and a vocabulary file that holds more tokens than the model scores. It
resolves the `vocabulary` of the task section against the directory of the model file; the
`vocabulary` of the data block is relative to the working directory, as every path of a data
block is. The two keys name the same file: the data block encodes with it and the report
decodes with it. The row prints the prompt followed by the continuation.

The row picks its generator from a table of two rows by the `cache` of the task section,
which is true when the section leaves it out:

| `cache` | Generator | Runs |
| --- | --- | --- |
| `true` | `Language::Generation::CachedGenerator` | One position per token over a step the row traces with `Train::build_incremental_graph` and compiles into its own pool |
| `false` | `Language::Generation::WindowGenerator` | One forward pass of the window per token over the step of `PreparedInference` |

The report names the generator on its `Generator` line.

`PreparedInference` carries the published outputs and the `ExecutionBackend` beside what it held, since
this row names its one output and allocates what it feeds. It also has two pointers that are
null unless the driver sets them: `built_model`, the `NN::ModelGraph`, and `state`, the loaded
`NN::ModelState`. The cached row traces a second form of the model from the first and binds
it to the second, and returns `Unsupported` when either is null. `inference.cpp` does not set
them yet, so a model whose section does not state `"cache": false` is refused until it does;
the window step it compiles is then unused by the cached row.

The check that a model publishes exactly one output now applies to a model without a task
only. A detector publishes one output per head.

## Two summaries

The driver prints the predicted-class distribution and top-1 agreement with the labels. The
distribution alone cannot tell a perfect model from a random one on class-balanced data,
because both give a uniform spread, so it is printed beside the agreement and not in its
place.

Reading `Batch::labels` names no loss and no objective. Labels are part of the `Dataset`
seam, and top-1 agreement is a property of the data and the output, not of what the model
was trained to minimise. The driver reports it only when the model's output width equals the
dataset's class count. When they differ the two are not comparable, and the driver says so
and prints no number.
