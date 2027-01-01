# Running models

The `sushiai` commands that train, run, import, export and tokenize from files: `train`, `inference`, `import`, `export` and `tokenize`. The build and test commands are in the [CLI guide](CLI_GUIDE.md).

## `sushiai train` and `sushiai inference`: config-driven runs

```bash
sushiai train      applications/examples/heavy_mlp/train.json
sushiai inference  applications/examples/heavy_mlp/model.json \
                   applications/examples/heavy_mlp/heavy_mlp.sushi \
                   applications/examples/heavy_mlp/eval.json
```

`sa` and `sushiai` are the same program (`cli/pyproject.toml` binds both), so these work under
either name; they are spelled `sushiai` here because that is how the design document names them.

[`examples/mnist_cnn/`](../../applications/examples/mnist_cnn/README.md) holds a second set of the three
files, for a convolutional network on MNIST. Its README says where the IDX files go.

### What the two commands are for

A model's architecture lives in a JSON file rather than in the C++ type system, and these two
drivers consume it. The point is not convenience: it is that
`applications/programs/source/train.cpp` contains **no layer, loss, dataset or optimizer type name**
and therefore never has to be edited as the library grows. Every one of those arrives through a
constant registry table keyed by a string out of the configuration, so adding a layer type or a
detection loss is a table row and a factory function in the library.

### The three documents

| File | Describes | Named by |
|---|---|---|
| `model.json` | the architecture alone | `train.json`, and `inference`'s first argument |
| `train.json` | objective, data, optimizer, epochs, checkpoint | `sushiai train` |
| `eval.json` | the data to evaluate on | `inference`'s third argument |

```json
{
  "sushiai_model": 1,
  "input": { "features": 6 },
  "layers": [
    { "type": "linear", "units": 256 },
    { "type": "gelu" },
    { "type": "linear", "units": 4 }
  ]
}
```

```json
{
  "sushiai_train": 3,
  "model": "model.json",
  "objective": { "type": "cross_entropy" },
  "data":      { "type": "rings", "batch_size": 64, "batches": 64,
                 "classes": 4, "seed": 3735928559 },
  "optimizer": { "type": "adamw", "learning_rate": 3e-3, "weight_decay": 0.01 },
  "epochs": 50,
  "checkpoint": "heavy_mlp.sushi"
}
```

Four things about the schema are worth knowing before you write one, and each
closes a way of being silently wrong:

- **Each document leads with a version key.** A format change is then an error
  rather than a misread. The newest training file states version 9, and a file of
  version 1 to 8 still reads. A file that states a key younger than its version is
  refused: `cluster` came with version 2, `deterministic` with 3, `checkpoint_every`
  with 4, `work_sharing` with 6, `replay` with 8 and `product_precision` with 9, and the tables below mark the keys
  of version 7. A `device_split` list is refused in every version; `work_sharing`
  replaces it.
- **`units` is an output width only.** The input width is chained from
  `input.features`, so a dimension mismatch between adjacent layers is not
  expressible.
- **An unknown key is an error, not an ignored one.** A typed `"unitss": 256`
  must not train silently against a default, so the message lists what the
  layer *does* accept. An unknown `type` likewise lists every type the build
  has.
- **Relative paths resolve against the configuration file's own directory**,
  not your working directory, so `sushiai train applications/examples/heavy_mlp/train.json`
  works from the repository root and a configuration directory can be moved
  without editing what is inside it. This holds for `model`, `weights`,
  `checkpoint` and the `root` or `directory` of a `data` block.

### Starting weights, a schedule and data from files

Optional parts of `train.json`:

| Key | Holds |
| --- | --- |
| `weights` | A `.sushi` file loaded by name before training, in place of the initialiser. A name, shape or element type that differs is an error |
| `fresh_weights` | Version 7 and later, with `weights`. A list of name patterns, `*` standing for any run of characters. A matching entry is not read from `weights` and starts as in a run from scratch, so its shape may differ: `["*.cls_preds.*"]` takes a one-class YOLOX checkpoint into a model of three classes. A pattern that matches no entry of the model is an error |
| `resume` | A `.sushi` checkpoint a run of the same model, optimizer and `seed` wrote. It loads the model state as `weights` does and the run state with it: the optimizer's step count and its momentum buffers or moments, and where the run stood. A file states `weights` or `resume`; both is an error |
| `seed` | An integer of 0 or above, 0 when absent. It seeds the random sites of the training graph, which are the `dropout` and `droppath` rows and the dropout of a LoRA or DoRA adapter, and the initialisers, so a run without `weights` starts from other values under another seed. The `seed` of a `data` block is a different key: it seeds the data |
| `schedule` | `{ "type": "step", "base_rate": ..., "warmup_iterations": ..., "warmup_power": ..., "steps": [...], "scales": [...] }`. `type` is `step` when absent, or one of `cosine`, `wsd`, `one_cycle`, `cosine_restarts`, `linear` and `inverse_sqrt`; the keys of each type are in `modules/core/optim/README.md`. A file with a schedule states its rate there: `learning_rate` in `optimizer` is then an error |
| `data` with `reader` | A dataset read from files, in place of `type` |
| `deterministic` | Version 3 and later. A boolean, `true` when absent. While it is `true`, the same files, seed and device give the same weights after every step, bit for bit, and a key that asks for an unordered path is refused when the file is read, naming the key. `false` opens such paths. One key asks for one: a `cluster` replica with `"if_absent": "local"`, or `"wait"` once its `wait_ms` has passed, runs a lost worker's replica on the master's device, so a file that states either also states `"deterministic": false`. The data loader hands batches over in index order whatever `workers` and `prefetch` say |
| `cluster` | Version 2 and later. The replicas that train the model on several machines. Its fields are in `modules/core/distribution/README.md` |
| `work_sharing` | Version 6 and later. `"off"`, the default, runs every operation whole. `"time"` and `"energy"` let the runtime cut an operation that states a split into parts on several devices, sized for the shortest step or the least energy |
| `product_precision` | Version 9. `"float32"`, the default, keeps every bit of a factor. `"tensor_float32"` lets a device with float32 matrix units, such as an NVIDIA GPU of Ampere or newer, round each factor of a matrix product or convolution to 11 bits. The trained weights then differ from those of a `"float32"` run. It is no gain on an RTX 3080 Ti, where a 4096 x 4096 product takes 10.3 ms rounded and 7.0 ms exact |
| `replay` | Version 8 and later. A boolean, `true` when absent. `true` records a step whose tasks all allow it as one command graph of the device and launches it with one submission; `false` submits every task at every step. Both train the same bytes |
| `precision` | Version 7 and later. `"fp32"`, the default, or `"fp16"`, which trains in mixed precision: the compute-bound operations run in half and the rest stay in the type of the model. An fp16 run scales its loss, and a step whose gradients overflow changes no parameter and halves the scale. The object form `{ "type": "fp16", "loss_scaling": ... }` turns the scaling off with `false` or states its options; a file with a `cluster` section states `false` |
| `fusion` | Version 7 and later. `false` turns the fusion pass off, and `{ "disabled": ["gemm+bias+relu"] }` leaves the fused forms it names unmatched. Every form is on when the key is absent |
| `rematerialise` | Version 7 and later. `"im2col"`, the default, recomputes a stored im2col result at its later readers, which shortens the span of a step that holds each column matrix; `"off"` keeps the stored result |
| `parameter_groups` | Version 7 and later. The rule that gives parts of the model their own learning rate and weight decay. An array of `{ "match": "backbone.*", "lr_scale": 0.1 }` rules is tried in order, each `*` standing for any run of characters in a parameter name; a rule may also state `weight_decay` and `decays`. `{ "type": "llrd", "decay": 0.75 }` lowers the rate of each block by its depth, and `{ "type": "mup", "width_mult": 4 }` divides the rate of the hidden weights by the width. A rule that takes no parameter is an error |
| `grad_accum_steps` | Version 7 and later. A positive whole number, 1 when absent: the batches one update reads. Above 1 the run sums the gradients of that many batches, and of the batches an epoch leaves over, and applies their mean in one update, so a batch that does not fit in memory is trained as several smaller ones. A schedule and `checkpoint_every` count updates. A cluster run refuses a value above 1 |
| `multi_scale` | Version 7 and later, detection runs only. `{ "sizes": [[640, 640], [512, 512]], "every": 10 }` draws one of the sizes, height first, from `seed` for each block of `every` (10) batches, resizes that block's images and boxes to it and trains them through a step compiled for that size. The steps share the weights and one update. Every size must suit the model, a multiple of its largest stride for a detector. Validation, `sushiai inference` and the memory figures of `sushiai inspect` stay at the data's size. A classification or language run and a file with a `cluster` section refuse the key |
| `ema` | Version 7 and later. An object that makes the run keep a running average of its weights and of the running statistics of its normalisations, updated after every optimizer update. `decay` (0.9999) is the decay the average rises to over `warmup_tau` (2000) updates, `update_every` (1) averages every n-th update, and `"swa_mode": true` keeps the uniform mean of the updates after `swa_start_step` instead. The run checkpoint holds the average, so a resumed run goes on with it; a cluster run refuses the key |
| `freeze`, `freeze_batchnorm`, `warmup`, `nominal_batch_size`, `initialization` | Version 7 and later. What stays fixed, how the rate rises, the batch size the weight decay is stated for and how the first weights are drawn. [`applications/programs/README.md`](../../applications/programs/README.md) describes them |
| `sam` | Version 7 and later. `{ "rho": 0.05, "adaptive": false }` trains with SAM: each step runs a pass at the weights, moves them `rho` along the normalised gradient, runs a second pass there, and updates the original weights with its gradient, so a step costs two passes. `adaptive` is ASAM, which scales the move by each weight's size. The reported loss is that of the second pass. A run of several `grad_accum_steps` and a `cluster` run refuse the key |
| `averaged_weights` | Version 7 and later, and only with `ema` or a schedule-free optimizer. The file the averaged weights are written to when the run ends, resolved like `checkpoint`; `sushiai inference` reads it like any weights |
| `checkpoint_every` | Version 4 and later, and only with a `checkpoint` path. `{ "batches": N }` or `{ "epochs": N }`, a positive integer: the run writes `checkpoint` after every N-th update, or after the last batch of every N-th epoch, and not after the last update, where it writes the final checkpoint anyway. Each write replaces the file whole, and a run that stops can go on from it through `resume`. A write stalls the run for the time of the write, 70 MB for YOLOv3-tiny. A file with a `cluster` section refuses the key |

The `optimizer` block names one of ten types. Each takes `learning_rate`, `clip_norm` and
`gradient_transforms`, each but `composite` `weight_decay` and `decay_all`, and no unknown key:

| `type` | Its other keys | Update |
| --- | --- | --- |
| `sgd` | `momentum`, `dampening`, `nesterov` | SGD with momentum and a coupled weight decay |
| `adamw` | `beta1`, `beta2`, `eps`, `cautious`, `cautious_weight_decay` | AdamW, with a decoupled weight decay. `cautious` steps only the elements whose momentum agrees with the gradient; `cautious_weight_decay` decays only the elements the step moves towards zero |
| `adopt` | `beta1`, `beta2`, `eps` | ADOPT: Adam with each gradient divided by the second moment of the steps before it. The first step moves nothing |
| `lamb` | `beta1`, `beta2`, `eps`, `weight_norm_floor`, `weight_norm_ceiling` | AdamW's direction, scaled on each decaying weight to the norm of that weight, held between the floor and the ceiling |
| `lion` | `beta1`, `beta2` | A step of the rate against the sign of an interpolated momentum |
| `musgd` | `momentum`, `nesterov`, `muon`, `sgd` | SGD with momentum, plus an orthogonalised direction on every weight of rank 2 or more; `muon` and `sgd` weigh the two on such a weight |
| `muon` | `momentum`, `nesterov`, `orthogonalizer`, `ns_steps`, `scale` | A step along the orthogonalised momentum of each weight, every one of which must be a matrix: `ns_steps` (5) rounds of `polar_express` or `newton_schulz`, scaled by `aspect` or `rms`, with a decoupled weight decay |
| `schedule_free_adamw`, `schedule_free_sgd` | `beta1`, `beta2`, `eps`; `momentum` | AdamW or SGD that average their iterates instead of needing a decaying rate. The run validates, and writes `averaged_weights`, with the average |
| `composite` | `parts` | One optimizer per part of the model. Each entry of `parts` holds an `optimizer` block and the weights it takes: `match`, a name pattern, `exclude`, a list of patterns, and `min_rank`. The first entry that takes a weight updates it. `learning_rate` is here a factor on the rate each part states, and only the composite states `clip_norm` and `gradient_transforms` |

`gradient_transforms` is an array of `{ "type": ... }` objects that rewrite the gradients before
each update, in the order written: `zero_nans`, `clip_by_value` (`limit`), `clip_by_block_rms`
(`threshold`), `adaptive_grad_clip` (`clipping`, `eps`), `centralize`, and `clip_by_global_norm`
(`max_norm`), which goes last and is what `clip_norm` spells. See `modules/core/optim/README.md`.

A `data` block with `reader`:

| Key | Default | Meaning |
| --- | --- | --- |
| `reader` | required | `yolo_txt`, `image_folder`, `image_file`, `idx`, `cifar`, `coco_json`, `voc_xml`, `mask_png` or `csv` |
| `task` | required | `detection`, `classification`, `binary`, `multi_label`, `regression` or `segmentation` |
| `root` | required | The dataset's directory, resolved against the directory of the file that states it |
| `split` | `"train"` | As the reader takes it |
| `batch_size` | 16 | |
| `input` | required | `[height, width]` of the network input |
| `channels` | 3 | |
| `fit` | The model file's, else `letterbox` for `detection` and `segmentation` and `resize` for the other tasks | `resize` scales each axis on its own; `letterbox` scales both by one ratio and pads; `darknet_letterbox` is Darknet's `letterbox_image`: the scaled sides and the offsets truncate, the padding is 128 and the image is scaled up as well as down. A `fit` other than the model file's is an error |
| `letterbox_padding`, `letterbox_scale_up` | 114, false | With the `letterbox` fit, the padding byte in [0, 255] and whether an image smaller than `input` is scaled up; an error beside another fit |
| `classes` | The count the samples name | `yolo_txt` requires it |
| `max_objects` | required for `detection` | The object slots of one image; an image with more is an error |
| `cache`, `cache_side` | none, 0 | A directory of raw images written on the first pass and read afterwards; `cache_side` bounds the longest side |
| `shuffle`, `seed` | false, 0 | A sample order drawn anew at each epoch from the seed |
| `pipeline` | `"none"` | `"default"` runs mosaic, the affine warp, flips and colour on each sample. `"darknet"` crops each sample by Darknet's jitter, resizes the crop to `input` and distorts its colour; it reads `jitter`, `hue`, `saturation` and `exposure`. An object states the default pipeline with other values, `{ "preset": "default", ... }`, or a list of stages, `{ "type": "compose", "stages": [...] }`; `modules/vision/datasets/README.md` lists the keys and the stages |
| `jitter`, `hue`, `saturation`, `exposure` | 0, 0, 1, 1 | Keys of the `"darknet"` pipeline, refused beside any other. `jitter` in [0, 0.5) moves each crop edge by up to that fraction of the side, past the image where the edge pixel repeats; `hue` in [0, 1] shifts the hue by up to that fraction of the circle either way; `saturation` and `exposure`, each at least 1, scale by a factor drawn in [1/s, s] as Darknet's `rand_scale` does. A sample with a mask is an error. `sushiai import darknet` writes the four from the `.cfg`, with Darknet's defaults 0.2, 0, 1 and 1 for what it omits |
| `workers`, `prefetch` | 0, the worker count | Threads that read batches ahead, and how many batches they hold |

`applications/examples/yolov7_tiny/` holds a training file that uses all three.
`applications/programs/README.md`, section "Precision, fusion and rematerialisation", says what
`precision`, `fusion` and `rematerialise` accept and what a run does with each; its sections
"Parameter groups", "One update over several batches" and "A running average of the weights" do
the same for `parameter_groups`, `grad_accum_steps` and `ema`.

### One objective over several outputs

A model that publishes several outputs trains through objectives that each name the one they read. The
dense objectives and the [classification losses](../../modules/layers/train/source/class_losses.md)
share three keys; `sum` adds the losses of its `terms`, and `scheduled_sum` ramps their weights:

| Key | Holds |
| --- | --- |
| `output` | The name of the model output the term reads. Without it the term reads the model's only output |
| `type_mask` | `true`, or `{ "columns": k, "column": c }`: the loss keeps the rows the batch role `type_mask` marks with 1, read as `[N]` or as column `c` of `[N, k]` |
| `target` | The name of the batch role the term reads its targets from, in place of `labels` (`values` for `mean_squared_error`) |

```json
"objective": {
  "type": "sum",
  "terms": [
    { "type": "cross_entropy", "output": "choice", "target": "choice",
      "type_mask": { "columns": 3, "column": 0 } },
    { "type": "mean_squared_error", "output": "number", "target": "number",
      "type_mask": { "columns": 3, "column": 2 } }
  ]
}
```

A dataset that mixes several kinds of question publishes one role of targets for each kind, and each
term keeps the rows of its own kind with `type_mask`. The roles a model reads beside its input are the
`inputs` of its model file (`docs/guides/MODEL_FILE.md`). `applications/examples/decision_model/`
holds both files for a model that answers a choice, a yes or no and a number.

### Training a detector

A detector's `objective` names its engine. `{ "type": "anchor" }` trains a model whose `task` is
`anchor_detection`, with the deltas of each head computed on the host; `{ "type": "anchor_free" }`
trains one whose `task` is `anchor_free_detection`, with the loss evaluated as a graph on the device
and the label assignment on the host. Both start the biases of a fresh run from the strides the
trace gives. `{ "type": "yolox" }` trains one whose `task` is `yolox_detection`. The loss gains are keys of the objective; the detect and training READMEs list them.
`sushiai inference` reports the detections of every image and the mAP at IoU 0.5. Give it one image
file (`.jpg`, `.jpeg` or `.png`) in place of the evaluation file and it lists that image's
detections in the pixels of the file and scores nothing.

The example folders `applications/examples/yolov3_tiny`, `yolov4_tiny`, `yolov5n`, `yolov8n`,
`yolo11n` and `yolo26` hold a model, a training file and an evaluation file over coco128, and each
README names the commands. None of them is a preset: each model is the JSON its rows compose.

### Training on a cluster

A `cluster` section trains one model over several machines. Only a distributed build
(`sa build --distributed`) reads it; any other build refuses the file and names the flag that builds
it. [Training on a cluster](TRAINING_ON_A_CLUSTER.md) describes the section, `sushiai_worker` and
what a run does when a worker is missing, lost or slow.

### Resuming a run

`sushiai train` writes run state into every checkpoint, so the file `checkpoint` names is
also the file a later run can state as `resume`:

```json
"resume": "heavy_mlp.sushi",
"checkpoint": "heavy_mlp.sushi"
```

The resumed run goes on at the iteration the saved one stopped at. A `schedule` reads that
count, so warm-up is not repeated and a step that was passed stays passed; AdamW keeps its
moments and SGD its momentum.

It also goes on at the epoch index the saved one stopped at. A dataset with `shuffle` draws
the order of an epoch from its own seed and the epoch index, so the resumed run reads the
orders the saved run would have read next, and a dropout layer draws the masks it would have
drawn next. A run of 20 epochs, saved and resumed for 30 more, trains on the same batches
under the same masks as one run of 50. `epochs` counts the epochs of this run, not of both.

The `seed` has to be the one the saved run stated. A checkpoint written under `"seed": 7`
and resumed under `"seed": 8`, or under no `seed`, is refused with both numbers.

The optimizer has to be the one that wrote the file. A checkpoint of `sgd` resumed under
`adamw` is refused with both names, and so is SGD with momentum resumed from a run without
it, with the name of the record that is missing. A weight file with no run state, such as
the `weights.sushi` of `sushiai import` or a checkpoint written before version 2 of the
format, is refused as `resume` and says to state it as `weights`. So is a checkpoint whose
run state holds no `run.seed` record, which a build from before the seed existed wrote.

`sushiai inference` and `weights` read the same file and leave the run state unread.

### Validation, early stopping, checkpoints and metric files

A training file of version 7 can evaluate held-out data behind an epoch, stop when a value
stops improving, keep the best checkpoints and write what each epoch measured to a file:

```json
"validation": {
    "data": {"type": "rings", "batch_size": 8, "batches": 4, "classes": 4, "seed": 11},
    "every_epochs": 1
},
"early_stopping": {"metric": "accuracy", "mode": "max", "patience": 5},
"checkpoint_policy": {"directory": "checkpoints", "metric": "accuracy", "mode": "max",
                      "keep_top_k": 3},
"spike_guard": {"sigma_threshold": 8, "max_consecutive": 5},
"metric_sinks": [{"type": "jsonl", "path": "metrics.jsonl"},
                 {"type": "csv", "path": "metrics.csv"}]
```

| Key | Members | Default |
| --- | --- | --- |
| `validation` | `data`, a data block like the file's own; `every_epochs`; `use_ema` | every epoch; the trained weights |
| `early_stopping` | `metric`, `split`, `mode`, `patience`, `min_delta` | `loss`; 10 observations; a margin of 0 |
| `checkpoint_policy` | `directory`, `metric`, `split`, `mode`, `save_last`, `save_best`, `keep_top_k` | `loss`; `last.sushi` and `best.sushi`; no epoch file |
| `spike_guard` | `sigma_threshold`, `decay`, `warmup_steps`, `max_consecutive` | 8 deviations; 0.99; 100 steps; 5 in a row |
| `metric_sinks` | an array of `{"type", "path"}`; the types are `jsonl` and `csv` | none |

`metric` is `loss` or a metric the objective measures, and `split` is `train` or `validation`.
`split` defaults to `validation` in a file that has one. `mode` is `min` or `max`; it may be
left out for `loss` alone. The validation data reads the batch size of the training data and
measures the objective's metrics, not a loss, so a file with `validation` names a metric in
`early_stopping` and `checkpoint_policy` or sets their `split` to `train`. `use_ema` evaluates
the averaged weights of a file that states `ema`.

`patience` counts observations of the watched value. With `every_epochs` of 2 and a watched
validation metric, a patience of 5 waits ten epochs. A run that stops early prints the epoch
it stopped behind and saves its `checkpoint` as a finished run does.

`checkpoint_policy` writes run checkpoints, each a file `resume` accepts. `last.sushi` follows
every epoch. `best.sushi` follows each new best value. `keep_top_k` above 0 also keeps
`epoch_<n>.sushi` for the best epochs and deletes the file a better epoch displaces. A
relative `directory` and a relative sink `path` resolve against the training file.

The guard watches the loss of every step. A loss that is not a number, or one more than
`sigma_threshold` deviations above the running mean of the losses, is a spike: the run logs a
warning and goes on. `max_consecutive` spikes in a row end the run with an error that says to
lower the learning rate or state `clip_norm`. The first `warmup_steps` finite losses are not
judged; a loss that is not a number is a spike from the first step.

Each sink receives one record per epoch for the training batches and one for each validation.
A JSONL file holds one object a line:

```json
{ "split": "train", "epoch": 3, "updates": 24, "loss": 0.41, "accuracy": 0.87 }
{ "split": "validation", "epoch": 3, "updates": 24, "accuracy": 0.84 }
```

A CSV file has the columns `split`, `epoch`, `updates`, `loss` and one per metric, with an
empty cell where a record has no value. `epoch` and `updates` count over the whole training,
so a resumed run appends to the files of the run it resumes and goes on numbering.

A resumed run needs the same `early_stopping` and `checkpoint_policy` keys as the run that
wrote the checkpoint, because the checkpoint holds their counts. A detection run reads
all five and measures `map50` and `map50_95` behind a validation. A `cluster` run reads none and
refuses a file that states one.

### Stopping a run with Ctrl+C

`"save_on_signal": true`, beside a `checkpoint`, lets you stop a long run without losing it.
The first Ctrl+C, or a SIGTERM, lets the update in progress finish, writes `checkpoint` and
exits with code 130. The run prints where it stood:

```
interrupted: a resumed run goes on at batch 12 of epoch 3
```

Name that file as `resume` to go on from the same batch. `epochs` counts the epochs of the
resumed run, and the rest of the interrupted epoch is the first of them; its train record
averages the batches read after the resume. A second Ctrl+C ends
the process at once and writes nothing. Without the key a signal ends the process as it always
did. A `cluster` run refuses the key.

### Layer types

`NN::register_layers` in `modules/layers/nn/include/SushiAI/nn/layer_registry.hpp` adds
eighteen layer rows; the table below lists the ones a dense or convolutional chain uses. The shapes below are per sample and leave out the batch axis. The chain
starts at `[input.features]`, and each layer receives the shape the layer
before it reports.

| `type` | Keys | Input | Output |
|---|---|---|---|
| `linear`, `cosine_linear` | `units` (required, positive); `use_bias` (`linear` only, default `true`) | `[features]` | `[units]` |
| `gelu`, `relu`, `tanh`, `sigmoid` | none | any shape | the same shape |
| `leaky_relu` | `slope` (default `0.01`, inside the open range 0 to 1) | any shape | the same shape |
| `unflatten` | `height`, `width`, `channels` (all required) | `[height * width * channels]` | `[height, width, channels]` |
| `conv2d` | `filters`, `kernel` (required); `stride` (default `1`), `padding` (default `0`), `dilation` (default `1`), `trailing_padding` (default `0`), `use_bias` (default `true`) | `[H, W, C]` | `[out_h, out_w, filters]` |
| `maxpool2d`, `avgpool2d` | `kernel` (required); `stride` (default: the kernel), `padding` (default `0`), `trailing_padding` (default `0`) | `[H, W, C]` | `[out_h, out_w, C]` |
| `global_avgpool` | none | `[H, W, C]` | `[C]` |
| `flatten` | none | any shape | `[element count]` |
| `upsample` | `scale` (default `2`, at least `1`) | `[H, W, C]` | `[H * scale, W * scale, C]` |

`kernel`, `stride`, `padding` and `dilation` each take an integer, which sets
both axes, or a two-entry `[h, w]` array. A padding applies to both sides of
its axis. A convolution reads its input channel count from the shape before
it, so there is no key for it.

Images enter a model flat. A model that convolves starts with `unflatten`,
and a `linear` layer after an image-shaped layer needs a `flatten` before it.
The factories refuse both mistakes and name the missing layer.

### Dataset types

`Data::register_datasets` adds `rings` and `mixture`, the vision registration adds `mnist`, and the
language registration adds `tokens`, `prompt` and `decisions`. `modules/core/data/README.md` describes
`mixture`, and `modules/language/datasets/README.md` the three of the language registration.

| `type` | Keys |
|---|---|
| `rings` | `batch_size` (default `64`), `batches` (`64`), `classes` (`4`), `distractors` (`4`), `ring_width` (`1.0`), `position_noise` (`0.12`), `seed`; all optional |
| `mnist` | `directory` (required); `split` (`"train"` or `"test"`, default `"train"`), `batch_size` (default `64`), `max_samples` (default `4096`; `0` loads every sample) |

`mnist` reads the four uncompressed IDX files under their original names and
stops with an error that names them when the split's two files are not in
`directory`.

### Inference in half precision

`sushiai inference <model.json> <model.sushi> <eval.json> --precision fp16` runs the forward pass in half
precision. The weight file stays as it is: the program converts a copy of the weights once, before the first
batch. Convolutions, activations and the layers that move elements compute in half; normalisations that were
not folded, exponentials and row sums keep float32, and so does every output. The boxes of a detector move by
a fraction of a pixel. The first layer, which reads the 3 channels of the image, stays in float32, because half
is slower there. A GPU with half matrix units, such as an NVIDIA GPU of Turing or newer, runs the
convolutions on them; [`BENCHMARKS.md`](../reference/BENCHMARKS.md) holds the measured times.

A program behind the C interface asks for the same pass with `SUSHIAI_PRECISION_FP16` in the `precision`
field of `sushiai_detector_options_t`. SushiTrack's `st infer --precision fp16` does so.

### Why inference takes its data as an argument

The architecture file carries no data block, because it describes a model. So
`inference` needs to be told what to run on, and an optional flag that always
errored when omitted would be a lie about optionality. It traces the forward
pass only: no loss, no backward pass, no optimizer.

It reports the predicted-class distribution **and** top-1 agreement with the
labels the dataset supplies. The distribution alone would be useless: on
class-balanced data a perfect model and a random one both give a uniform
spread. Reading the labels names no loss and no objective: labels are part of
the `Data::Dataset` seam, and top-1 agreement is a property of the data and
the output rather than of what the model was trained to minimise. It is
reported only when the model's output width matches the dataset's class count,
because otherwise the two are not comparable and a number would be fiction.

### Profiling a run

Both commands take `--profile <profile.json>`, which records the run with SushiProfiler. The flag measures the run and changes nothing in it. [`PROFILING.md`](PROFILING.md) has the configuration and how to read the record.

### Exit codes and output

Both exit `0` on success and non-zero on any configuration or runtime error,
printing the library's own diagnostic, which names the file, the key and what
was found. Both print a `compiles: 1` line; two CTest cases pin it, the same
way `sa demo mlp`'s is pinned.

## `sushiai import`: a model of another framework

```bash
sushiai import darknet yolov7-tiny.cfg yolov7-tiny.weights --output models/yolov7_tiny
```

| Argument | Meaning |
| --- | --- |
| `<format>` | The importer to read with. A build with the vision domain has `darknet`, `ultralytics`, `onnx` and `caffe`; a format with no importer is refused with the formats that have one |
| `<files...>` | The files of the other framework, in the order the format states them. `darknet` takes a `.cfg` and optionally a `.weights`; `ultralytics` takes one `.pt`; `caffe` takes a `.prototxt` and optionally a `.caffemodel`; `onnx` takes one `.onnx` |
| `--output`, `-o` | The directory that receives the files; it is created when absent |
| `--task` | A JSON file holding an object with a string `type`, which becomes the `task` section of `model.json`. An importer that writes a task section itself refuses the flag |
| `--force` | Replace a file that is already there. Without it an existing file stops the import before anything is written |

An import changes the format of a model and not its licence. The weights keep the terms their author
published them under: Ultralytics publishes its checkpoints under the AGPL-3.0, for example. Read those
terms before you ship `weights.sushi` or a model trained from it.

It writes three files into the directory:

| File | Holds |
| --- | --- |
| `model.json` | The architecture, with its task section |
| `weights.sushi` | The weights, when the foreign files held any |
| `train.json` | `model`, `weights`, `data`, `"checkpoint": "trained.sushi"` and the training recipe the foreign files state |

The run prints the format, each input file, the size of the model and the tensor count,
one `wrote <file>` line per file, and then a list of notes. A note names each value of the
foreign files that none of the three files holds; for Darknet these are `batch`,
`subdivisions`, `max_batches`, `angle`, `mosaic`, `random`, `resize` and `cls_normalizer`.

`train.json` is not ready to run. No foreign file names a dataset. A Darknet import writes a
`data` block that holds only the `darknet` pipeline and its `jitter`, `hue`, `saturation` and
`exposure`; the other importers write `"data": null`. `sushiai train` refuses the file until you
name the reader and its folder. Without a
`.weights` file there is no `weights` key and a run initialises the model.

The command creates no engine and needs no device.

### `sushiai import caffe`: a Caffe net

```bash
sushiai import caffe lenet.prototxt lenet.caffemodel --output models/lenet
```

The command reads a deploy prototxt and, when given, the caffemodel with its weights, and writes
the three files above. The layers it translates are `Input`, `Convolution`, `Pooling`, `ReLU`,
`InnerProduct`, `Concat`, `Eltwise`, `Softmax`, `Dropout`, and `BatchNorm` with the
`Scale` after it, which become one normalisation row. A net with a layer outside that list is
refused with one message that names every such layer, so one run shows the whole gap.

Three differences from Caffe show in the written files. The model reads `[H, W, C]` images, so
convolution weights are stored `[out, kh, kw, in]` and the inputs of an inner product follow the
order of a flattened `[H, W, C]` image. A `Softmax` becomes a `softmax` row, and a net that ends in
it publishes the probabilities. `Eltwise` with `SUM`, `PROD` or `MAX` becomes `add`, `mul` or
`maximum` rows, and a grouped `Convolution` states `groups`. The import writes no task section; a
Caffe net states none.

### `sushiai import onnx`: an ONNX graph

```bash
sushiai import onnx detector.onnx --output models/detector --task detector_task.json
```

The command reads an ONNX file of opset 13 or newer with one float32 image input `[N, C, H, W]`
whose C, H and W are stated, and writes the three files above. The operators it translates are
`Conv`, `BatchNormalization`, `Relu`, `Sigmoid`, `Mul` (only as the SiLU of a `Sigmoid` and its own
input), `Add`, `Sub`, `Div`, `Softmax`, `Transpose`, `Concat`, `MaxPool`, `Resize`, `Reshape`,
`Slice`, `Split`, `Flatten`, `Gemm`, `MatMul`, `Identity` and `Constant`, each in the forms
[`modules/vision/importers/README.md`](../../modules/vision/importers/README.md) lists. A graph with
a node outside those forms is refused with one message that names every such node, so one run shows
the whole gap.

The model reads `[H, W, C]` images, so convolution weights are stored `[out, kh, kw, in]`, and an
output flattened from an image lists its features as `(H, W, C)` where ONNX lists `(C, H, W)`. An
ONNX file states no task and no training recipe, so `model.json` has no `task` section until you
pass `--task`, and `train.json` states no recipe.

### `sushiai import weights`: a weight file for a model you wrote

A weight file holds tensors and no architecture, so it cannot produce a model file. When you
have written the model file yourself, `import weights` fills its state records from the weight
file and writes the `.sushi` file.

```bash
sushiai import weights model.json yolox_x.pth.tar --map yolox_map.json --output yolox_x.sushi
```

| Argument | Meaning |
| --- | --- |
| `<model.json>` | The model file whose parameters and buffers the weights fill |
| `<weights-file>` | A PyTorch file (`.pth`, `.pt`, `.pth.tar`) or a `.safetensors` file. The command reads the container from the first bytes of the file, not from its extension |
| `--map` | The name map, below |
| `--output`, `-o` | The `.sushi` file to write; its folder is created when absent |
| `--force` | Replace the output when it exists |

The name map is a JSON object with three optional keys:

```json
{
  "state_dict": "model",
  "rename": [{"from": "backbone.", "to": "body."}],
  "drop": ["num_batches_tracked"]
}
```

| Key | Meaning |
| --- | --- |
| `state_dict` | The key of the state dictionary inside a PyTorch file, such as `model` in a ByteTrack checkpoint. Leave it out when the file is the dictionary. A safetensors file has no nesting and ignores it |
| `rename` | Prefix rules applied to each tensor name, in order; the first rule that matches wins. An empty `from` matches every name |
| `drop` | Names the model has no record for. An entry matches a tensor whose name is the entry, or ends in a dot and the entry, so `num_batches_tracked` drops that buffer of every normalisation. Drops are read against the name as the file states it, before any rename |

The import is strict both ways. It fails, and writes nothing, when a record of the model has
no tensor, a tensor has no record, two tensors rename to one record, or a shape differs. One
message names every such entry, grouped by kind, so one run shows the whole gap. A tensor whose
shape is its record's is copied as it is. A convolution weight stored `[out, in, kh, kw]`, the
PyTorch layout, is permuted to the record's `[out, kh, kw, in]`, and a depthwise one stored
`[channels, 1, kh, kw]` to `[kh, kw, channels]`; any other difference of shape is refused as
misshapen. Values are read as float32 and stored in the record's element type, float32 or
float64.

## `sushiai export`: a model as the files of another framework

`sushiai export` is the other half of `import`. It writes a model file, its `.sushi` weights and
its training file as the files of ONNX, Caffe or Darknet, and a `.sushi` file as a safetensors or
PyTorch weight file. `sa export` forwards to it as `sa import` forwards to `sushiai import`.

```bash
sushiai export onnx model.json weights.sushi --output exported
sushiai export darknet model.json weights.sushi --output exported --training train.json --name yolov3_tiny
sushiai export weights torch model.json weights.sushi --output model.pth
```

| Argument | Meaning |
| --- | --- |
| `<format>` | The exporter to write with: `onnx` writes `<stem>.onnx`, `onnx_primitive` writes the same file in few operators, `caffe` writes `<stem>.prototxt` and, with weights, `<stem>.caffemodel`, and `darknet` writes `<stem>.cfg` and, with weights, `<stem>.weights`. A format with no exporter is refused with the formats that have one |
| `<model.json>` | The model file |
| `<weights.sushi>` | Optional. The model-state records of the file become the weights; a run state in it is not read |
| `--output`, `-o` | The directory that receives the files; it is created when absent |
| `--training` | The training file, for a format that states a training recipe: Darknet writes its keys into the `[net]` and `[yolo]` sections |
| `--name` | The stem of every written file, `model` when absent |
| `--force` | Replace a file that is already there. Without it an existing file stops the export before anything is written |

An exporter writes only the rows its importer reads back, so every exported file imports to the
same model and the same tensors. A row the format cannot state stops the export, and the message
names each such row by index and type. A value no file of the format holds, such as the task
section in ONNX and Caffe or the training file of a format without a recipe, becomes a note,
and the export goes on. The command prints the format, the inputs, the files written and the
notes, and creates no engine.

### `sushiai export onnx_primitive`: a model for an edge runtime

```bash
sushiai export onnx_primitive yolov4.json yolov4.sushi --output exported --name yolov4_edge
```

An edge accelerator often has no operator for Mish or a leaky ReLU, and some refuse a batch
normalisation. This format writes both activations in `Sigmoid`, `Relu`, `Mul`, `Sub` and `Div`
and folds each normalisation into its convolution. The weights mean the same and the outputs
agree up to rounding; the model is not retrained or quantised. Keep `model.json` and the `.sushi`
file for running and training with SushiAI, which computes Mish in one kernel. Imported back, the
file gives the same single `mish` and `leaky_relu` rows, without the normalisations.

### `sushiai export weights`: a weight file for PyTorch

```bash
sushiai export weights safetensors model.json weights.sushi --output model.safetensors
sushiai export weights torch model.json yolox_x.sushi --map yolox_map.json --output yolox_x.pth
```

The command writes each model-state record of the `.sushi` file, in its element type: float32,
float64 or half. A convolution kernel goes back to PyTorch's layout, `[out, kh, kw, in]` to
`[out, in, kh, kw]` and a depthwise `[kh, kw, channels]` to `[channels, 1, kh, kw]`; the model
file says which records are kernels. `--map` takes the name map of `import weights` and applies
each `rename` backwards, from `to` to `from`. Its `state_dict` names the key the PyTorch
dictionary is written under, and a safetensors file ignores it. A `drop` entry names a tensor
SushiAI has no record for, so it is not written and becomes a note, as does the
`num_batches_tracked` counter of each normalisation: `load_state_dict(strict=False)` loads the
file without it.

## `sushiai tokenize`: a vocabulary and a token file

```bash
sushiai tokenize train  corpus.txt --vocabulary-size 4096 --output vocab.savb
sushiai tokenize encode corpus.txt --vocabulary vocab.savb --output corpus.satk
```

The command exists in a build with the language domain.

| Argument | Verb | Meaning |
| --- | --- | --- |
| `<corpus>` | both | A text file; its bytes are read as they are. Exactly one |
| `--vocabulary-size <N>` | `train` | The tokens of the learned vocabulary, bytes and end-of-text included |
| `--vocabulary <file>` | `encode` | The vocabulary file `tokenize train` wrote |
| `--output <file>` | both | The file written |
| `--force` | both | Replace an output file that is already there. Without it an existing file stops the run before anything is read |

`train` learns a byte-pair vocabulary and prints the corpus with its size in bytes, the
token count with how many of the tokens are merges, and `wrote <file>`. `encode` prints the
corpus, the vocabulary with its token count, the number of tokens written, and
`wrote <file>`. The token file is what a `tokens` data block of a training file names.

`train` holds the whole corpus in memory. `encode` reads it a mebibyte at a time and holds
the ids, four bytes a token, until it writes them.

A verb other than `train` and `encode`, a missing corpus or output, a second corpus and a
flag with no value are each refused with the usage line.
