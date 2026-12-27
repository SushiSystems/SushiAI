# tools/reference

The scripts here run another project and write what it computes, for the tests to compare against.

| Files | Licence |
| --- | --- |
| `export_yolo26_reference.py`, `export_ultralytics_detections.py` | GNU Affero General Public License v3.0, the licence of the Ultralytics package they import; the text is `LICENSE-AGPL.txt` |
| Every other file | Apache License 2.0, as the repository |

`export_error.py`, `sacp_file.py` and `reference_files.py` hold what the scripts share: the errors, the
SACP encoder, and the tensors, layouts and manifest of a reference file. They import no other project,
and no script imports one of the two AGPL scripts, whose tests in `tools/tests/` do. The library, its
C++ tests and its CLI import nothing of this folder; a C++ test reads the files a script wrote.

`export_yolo26_reference.py` runs Ultralytics at commit
`ce1399439b93c490b648b55dedd0a6334f0199da` and writes what it computes to
the fixture folders of the tests that read it: `tests/vision/registration/fixtures/yolo26/`,
`tests/vision/detect/fixtures/yolo26/` and `tests/layers/nn/fixtures/batch_norm2d/`. Stages b and c of `docs/agent/2026_10_07_YOLO26/SPEC.md` compare
SushiAI against these files. Every number in them comes from a run; none is typed.

## Running

The exporter needs Python 3.11 with torch, numpy and the pinned Ultralytics. On the owner's
machine that is the conda environment `sushiai-yolo26-ref`.

```
conda run -n sushiai-yolo26-ref python tools/reference/export_yolo26_reference.py tests --seed 0
```

| Argument | Meaning |
| --- | --- |
| `TESTS_DIR` | The `tests/` folder; the five SACP files and `MANIFEST.json` go to the fixture folders below it |
| `--seed N` | Seed of the weights, the BatchNorm draws and the input image; default 0 |
| `--bn-state perturbed` | Default. Draws every BatchNorm weight, bias, running mean and running variance from the seed |
| `--bn-state initial` | Keeps torch's initial BatchNorm state: weight 1, bias 0, mean 0, variance 1 |
| `--external-weights DIR` | Writes `weights.sushi` to `DIR`; the manifest marks it `external` |

One run builds the model, does one eval-mode forward pass, one train-mode forward pass with one
loss evaluation and one backward. It takes about 6 seconds on two CPU threads. The exporter
calls `torch.set_num_threads(2)`, turns `torch.use_deterministic_algorithms` on, sets
`YOLO_OFFLINE=1` and replaces the socket connect and lookup calls with ones that fail, so a
download attempt ends the run with exit code 1. Two runs with the same seed on the same machine
produce byte-identical files. Building `DetectionModel` runs one extra 256 px forward inside
Ultralytics to find the strides (`ultralytics/nn/tasks.py:517`).

The exporter refuses to put more than 64 MiB (67108864 bytes) into the fixture folders and asks for
`--external-weights`. Git ignores `tests/**/fixtures/**/*.sacp` and tracks only `MANIFEST.json`,
so the ceiling bounds the working tree and not the repository. A seed 0 run writes 43354309
bytes. The exporter exits 1 with one line on stderr on any failure, 0 otherwise.

The torch-free parts (the layout rule, the feature map names, the writer and the arithmetic of the
running-variance candidates) are tested by `tools/tests/test_export_yolo26_reference.py`, the SACP
encoder by `tools/tests/test_sacp_file.py` and the manifest by `tools/tests/test_reference_files.py`.

## What the files hold

| File | Contents |
| --- | --- |
| `weights.sushi` | Every floating state-dict entry under its Ultralytics name, as the model stood before either pass |
| `model.pt` | The same model as `weights.sushi`, saved by `torch.save` as an Ultralytics checkpoint holds it: `model` in float32, `ema` None and `train_args` with `imgsz`; `tests/vision/importers/test_ultralytics_import/test_import.cpp` imports it |
| `input.sacp` | `image`, `[1, 640, 640, 3]` NHWC, uniform draws in [0, 1); torch receives `image.permute(0, 3, 1, 2)` |
| `forward.sacp` | Eval mode, BatchNorm on the running statistics in `weights.sushi`: six feature maps, twelve raw head outputs, both decodes, the top-k detections, the rows suppression keeps at a lowered confidence |
| `loss.sacp` | Train mode, BatchNorm on batch statistics: ground truth, loss items per branch, the inputs and the outputs of label assignment per branch, total loss, three gradients, one BatchNorm's running statistics after the pass |
| `batchnorm.sacp` | Train mode: two BatchNorm passes, each with its input, parameters, running statistics before and after, output, and two candidate values of the updated running variance |
| `MANIFEST.json` | Versions, seed, per file SHA-256 and size, per tensor name, dtype, shape, source and min, max, mean |

### Layouts

| Tensor | Reference shape | Written shape | Rule |
| --- | --- | --- | --- |
| Convolution weight, groups 1 | `[C_out, C_in, kh, kw]` | `[C_out, kh, kw, C_in]` | `permute(0, 2, 3, 1)` |
| Depthwise weight, groups = channels | `[C, 1, kh, kw]` | `[kh, kw, C]` | `squeeze(1).permute(1, 2, 0)` |
| Convolution bias, BatchNorm weight, bias, running mean, running variance | `[C]` | `[C]` | Unchanged |
| Feature map of a model row, raw head output per level | `[B, C, H, W]` | `[B, H, W, C]` | `permute(0, 2, 3, 1)` |
| Decoded boxes and scores | `[B, 4 + nc, A]` | `[B, A, 4]` and `[B, A, nc]` | `permute(0, 2, 1)`, then split |
| Assignment inputs and outputs | `[B, A]`, `[B, A, 4]`, `[B, A, nc]` | Same | Unchanged |

The first three rows are the "Weight importer" block of the SPEC. A state-dict tensor of any
other kind is written unpermuted and listed under `unspecified_layout` in the manifest; YOLO26n
has none. `num_batches_tracked` is a rank-0 integer counter and is not written; the manifest
lists the 114 skipped names.

Ultralytics concatenates the levels on the anchor axis (`ultralytics/nn/modules/head.py:176`).
The exporter cuts a raw head output back into its levels, so anchor `h * W + w` of a level is
element `[b, h, w, :]`. Decoded tensors and assignment outputs keep the concatenated axis:
levels in order, offsets 0, 6400 and 8000 at 640 px, recorded under `levels` in the manifest.

A foreground mask is boolean in torch and SACP has no boolean dtype, so it is written as
`int32` zeros and ones. A gradient takes the layout of the parameter it belongs to.

### Feature maps

`K_FEATURE_ROWS` lists the rows of `ultralytics/cfg/models/26/yolo26.yaml` whose eval-mode output
`forward.sacp` holds. A forward hook on each row copies what the row returned. A row the detect
head reads is named `features.level<n>` after its place among the head's inputs, and the exporter
fails unless it equals what the head received. Any other row is named `features.row<index>`.
`context.feature_rows` of `forward.sacp` maps each name to its row.

| Name | Row | Module | Written shape |
| --- | --- | --- | --- |
| `features.row9` | 9 | `SPPF`, the input of row 10 | `[1, 20, 20, 256]` |
| `features.row10` | 10 | `C2PSA` | `[1, 20, 20, 256]` |
| `features.level0` | 16 | `C3k2` | `[1, 80, 80, 64]` |
| `features.level1` | 19 | `C3k2` | `[1, 40, 40, 128]` |
| `features.row21` | 21 | `Concat` of rows 20 and 10, the input of row 22 | `[1, 20, 20, 384]` |
| `features.level2` | 22 | `C3k2` | `[1, 20, 20, 256]` |

### Assigner inputs

A forward hook on each branch's `TaskAlignedAssigner` captures the call's arguments and its
result. `<branch>.assignment.input.scores` is the first argument, `pred_scores.detach().sigmoid()`,
and `<branch>.assignment.input.boxes` the second, `pred_bboxes.detach() * stride_tensor`, in pixel
xyxy (`ultralytics/utils/loss.py:440-441`). `anchors.points` is the third. The ground truth the
assigner received is not written padded; `batch.batch_idx`, `batch.cls` and `batch.bboxes` hold
the rows it was padded from.

### Validation row counts

`forward.sacp` holds no output at the validator's confidence: with the seeded weights the largest
class score is `1.9e-4`, the reference validator keeps no row of either head, and SACP cannot hold
an empty tensor. The manifest records the run under `context.validation` of `forward.sacp` instead: the
arguments `ultralytics/models/yolo/detect/val.py:168-176` passes to `non_max_suppression`, which
suppression function it selects (`TorchNMS.nms`, or `torchvision.ops.nms` when torchvision is
imported), the rows kept per head and each head's largest score. The
confidence, 0.001, is typed from `ultralytics/engine/validator.py:145`, where the validator sets
it inside a call that needs a dataset.

### Suppression rows

`one2many.suppressed.detections`, `[300, 6]`, holds the rows `non_max_suppression` keeps of the
first image's one-to-many decode with the same arguments and `conf_thres` lowered to `1.8e-4`.
1542 of the seeded scores pass that confidence. `context.suppression` of `forward.sacp` records
the arguments, the candidate count and the row count, and the exporter fails when no score
passes. No two candidates overlap above the IoU threshold of 0.7, so the rows are the 300
highest-scoring candidates; candidates of equal score come in the order torch's `argsort` gave
them. Each row is x1, y1, x2, y2 in pixels, the score and the class index.

### Running variance factor

`batchnorm.sacp` answers one question: whether torch moves the running variance toward the
biased batch variance or toward that variance times n/(n-1), where n is the number of values a
channel's statistics are taken over, `N * H * W`. `loss.sacp` cannot answer it, because
`model.0.bn` has n = 102400 and the two forms differ by less than float32 resolves.

The file holds two cases. Every name starts with `batchnorm_factor.<case>.`.

| Case | Layer | Reference input | n |
| --- | --- | --- | --- |
| `unit` | One `torch.nn.BatchNorm2d(3)` passed through `initialize_weights` (`ultralytics/utils/torch_utils.py:674`), which sets eps 0.001 and momentum 0.03 | `[2, 3, 2, 2]`, standard normal draws | 8 |
| `model.9.cv1.bn` | That layer of YOLO26n, in the train-mode pass `loss.sacp` comes from | `[1, 128, 20, 20]` | 400 |

The unit layer's weight, bias and running statistics are drawn from the ranges of
`batch_norm_perturbation`, by a generator seeded with `--seed` that nothing else uses. A forward
pre-hook and a forward hook on the layer copy the tensors, so the model case costs no extra pass.

| Suffix | Holds | Layout |
| --- | --- | --- |
| `input`, `output` | What the layer received and returned | NHWC |
| `weight`, `bias` | The layer's parameters | `[C]` |
| `before.running_mean`, `before.running_var` | The running statistics when the pass began | `[C]` |
| `after.running_mean`, `after.running_var` | The running statistics torch left | `[C]` |
| `candidate.biased.running_var` | `before * (1 - momentum) + variance * momentum` | `[C]` |
| `candidate.unbiased.running_var` | `before * (1 - momentum) + variance * momentum * n / (n - 1)` | `[C]` |

`variance` is the biased variance of `input` over batch, height and width. The exporter computes
both candidates in float64 from the float32 tensors and rounds the result to float32.
`context.cases.<case>` of `batchnorm.sacp` records n, momentum, eps and, per candidate, its
factor, the largest absolute difference from `after.running_var` over the channels and whether
every channel is equal in float32. `matching_candidate` names the candidate whose difference is
at most `match_tolerance`, which is 4 float32 epsilons of the largest `after.running_var`. The
exporter fails unless exactly one candidate is that close.

The seed 0 run names `unbiased` in both cases. The differences it recorded:

| Case | `biased` | `unbiased` | `match_tolerance` |
| --- | --- | --- | --- |
| `unit` | 8.2741e-3 | 0, equal in float32 | 5.2864e-7 |
| `model.9.cv1.bn` | 1.3888e-5 | 1.1921e-7 | 6.9510e-7 |

## Detections of released checkpoints

`export_ultralytics_detections.py` runs the installed Ultralytics on released checkpoints and
writes what it detects outside the repository, into the folder that `SA_ULTRALYTICS_DATA_DIR`
names for `tests/vision/importers/test_ultralytics_import/test_detections.cpp`. Nothing it writes is tracked.

```
conda run -n sushiai-yolo26-ref python tools/reference/export_ultralytics_detections.py DATA_DIR COCO_IMAGES
```

| Argument | Meaning |
| --- | --- |
| `DATA_DIR` | The folder holding `<stem>.pt`; `references/` is written below it |
| `COCO_IMAGES` | The `images/train2017` folder of coco128 |
| `--count N` | Images taken in name order; default 16 |
| `--models` | Checkpoint stems; default `yolo26n yolov8n yolo11n yolov5nu` |

Each image is resized to 640x640 with OpenCV's bilinear rule and written as PNG to
`references/images/`, so neither side letterboxes it. Each checkpoint gives
`references/<stem>.json`: the Ultralytics version, the thresholds 0.25 and 0.7, and per image
its detections as class, score, x1, y1, x2, y2, highest score first. Prediction runs on the CPU
in float32. The exporter exits 1 with one line on stderr when a file cannot be read or written.

## SACP layout as written

SACP is SushiAI's checkpoint container. The exporter writes version 3 and nothing else, with
every integer little-endian and no padding or alignment between fields.

| Field | Type | Value | Taken from |
| --- | --- | --- | --- |
| Magic | `u32` | `0x50434153`, the bytes `SACP` | `K_CHECKPOINT_MAGIC` in `modules/layers/io/include/SushiAI/io/checkpoint_format.hpp`, written in `modules/layers/io/source/checkpoint_format.cpp` |
| Version | `u32` | 3 | `K_CHECKPOINT_VERSION` in `checkpoint_format.hpp` |
| Tensor count | `u32` | At most 4096 | `K_MAX_TENSOR_COUNT` in `checkpoint_format.hpp` |
| Run-state count | `u32` | 0: the files hold model state alone, so no owner name follows the records | `modules/layers/io/README.md`, section "The file, byte by byte" |
| Annotation count | `u32` | 0: no annotation record follows the header | the same section |

Then, per tensor, in order:

| Field | Type | Value | Taken from |
| --- | --- | --- | --- |
| Name length | `u32` | Bytes in the name, at most 256 | `K_MAX_NAME_LENGTH` in `checkpoint_format.hpp` |
| Name | bytes | UTF-8, no terminator | `checkpoint_format.cpp` |
| Dtype | `u32` | The `DataType` enumerator's value | `checkpoint_format.cpp` |
| Rank | `u32` | At most 6 | `K_MAX_RANK` in `modules/core/dtype/include/SushiAI/dtype/dtype.hpp` |
| Extents | `i64` per dimension | Each positive | `checkpoint_format.cpp`, which also checks it |
| Payload | bytes | Elements row-major, element count times element size | `checkpoint_format.cpp`; the size is `dtype_size` of the type times the element count |

`u32` is four bytes, low byte first; `i64` is eight bytes, low byte first, two's complement.

Dtype codes follow the order of `SushiBLAS::Core::DataType`
of SushiBLAS, with the element sizes `dtype_size` of `core/dtype` gives: `half` 0, `float32` 1, `float64` 2,
`complex32` 3,
`complex64` 4, `int32` 5, `int64` 6. The exporter writes `float32`, `int32` and `int64`.

Whether the C++ reader accepts a rank-0 record was not checked, so the one scalar,
`total_loss`, is written with shape `[1]`.

## Manifest format

`format_version` is 1. Keys are `snake_case`.

| Key | Holds |
| --- | --- |
| `ultralytics_commit`, `ultralytics_version`, `torch_version`, `python_version` | Read from the installed packages; the run fails if the commit is not the pinned one |
| `seed`, `thread_count`, `deterministic_algorithms` | The run's settings, read back from torch |
| `files[].name`, `sha256`, `size_bytes`, `location` | One entry per SACP file; `location` is `fixture_folder` or `external` |
| `files[].context` | The conditions of that file: mode, BatchNorm statistics used, level geometry, gains, assigner settings, box formats, validation row counts, suppression arguments and counts, running-variance candidates |
| `files[].tensors[]` | `name`, `dtype`, `shape`, `original_shape`, `layout`, `source`, `min`, `max`, `mean` |

`source` is the Ultralytics file, the first line of the function and its qualified name, found
with `inspect` at run time. `min`, `max` and `mean` are computed from the array whose bytes are
written; the mean is accumulated in float64.

| Version | Shipped in | Change |
| --- | --- | --- |
| 1 | Unreleased | First version |

## export_yolox_reference.py

Runs ByteTrack's YOLOX-X with one class under PyTorch and writes the raw head outputs of one image,
the reference for `applications/examples/yolox_x`. It imports `yolox`, which this repository does not
carry, so the script runs in the environment that has ByteTrack's YOLOX installed.

```
python tools/reference/export_yolox_reference.py mot17x.pth.tar frame.jpg build/yolox_ref
```

| Argument | Meaning |
| --- | --- |
| `CHECKPOINT` | ByteTrack's `mot17x.pth.tar`; the `model` state dictionary is loaded |
| `IMAGE` | One MOT17 frame |
| `OUTPUT_DIR` | Receives the two files below |
| `--size HEIGHT WIDTH` | The network input; default 800 1440 |
| `--mean R G B`, `--std R G B` | Passed to the installed `preproc` when it takes them, as ByteTrack's does; both are left out by default |

The image goes through the installed `yolox.data.data_augment.preproc`, so the pad value, the
position of the image in the input and any colour swap or normalisation are the ones YOLOX applies.
The model runs in eval mode and a forward hook on each of the nine predictors (`cls_preds`,
`reg_preds` and `obj_preds` of three levels) takes its output before any sigmoid or grid decoding.

| File | Contents |
| --- | --- |
| `yolox_x_reference.sacp` | `input`, the network input `[1, H, W, 3]` as the model received it, then `level0.classes`, `level0.boxes`, `level0.objectness` and the same for levels 1 and 2, all NHWC float32 |
| `yolox_x_reference.json` | The checkpoint and image names, the input size, the resize ratio and size, the pad value, the mean and std used and the yolox version |

The names are those `yolox_head_contract.hpp` fixes and `model.json` publishes. The torch-free parts
(names, letterbox geometry, the NCHW to NHWC move, the head records and the written files) are
tested by `tools/tests/test_export_yolox_reference.py`. The exporter exits 1 with one line on stderr
on any failure, 0 otherwise.

## export_yolox_loss_reference.py

Runs the loss of YOLOX 0.3.0 on head outputs drawn from a seed and writes what it computes, the
reference of the cases of `tests/vision/training/test_yolox_host_assignment.cpp` and
`test_yolox_objective.cpp` that skip without it. It needs no checkpoint and no image. The package is installed into `sushiai-yolo26-ref` without its dependency pins, which would
replace the environment's own packages:

```
conda run -n sushiai-yolo26-ref pip install --no-deps yolox==0.3.0 loguru tabulate win32_setctime
conda run -n sushiai-yolo26-ref python tools/reference/export_yolox_loss_reference.py tests
```

The input is three images of 64 pixels, the levels 8, 4 and 2 cells wide at strides 8, 16 and 32,
three classes, three boxes on the first image, one on the second and none on the third.

| Argument | Meaning |
| --- | --- |
| `TESTS_DIR` | The `tests/` folder; the two files go to `vision/training/fixtures/yolox_loss/` below it |
| `--seed N` | Seed of the head outputs; default 0 |

| File | Contents |
| --- | --- |
| `loss.sacp` | `ports.level<l>.<role>`, `truth.*`, the matched cells and their box and class targets, and, with the L1 term and without it, the loss, its four terms and the gradient of every port |
| `MANIFEST.json` | The versions, the seed, the file's SHA-256 and size and per tensor its shape and range |

Git tracks `MANIFEST.json` alone, so the test skips on a machine that has not run the exporter. The
loss, the assignment and the gradients come from `YOLOXHead.get_output_and_grid`, `get_losses`,
`get_assignments` and torch's backward; the box term is YOLOX's divided by its gain of 5. The
torch-free parts are tested by `tools/tests/test_export_yolox_loss_reference.py`. The exporter exits
1 with one line on stderr on any failure, 0 otherwise.

## export_yolox_onnx_reference.py

Runs a YOLOX ONNX file on the CPU and writes the detections it makes on letterboxed images, the
reference of `tests/vision/importers/test_onnx_import/test_yolox_detections.cpp`. It needs `onnx`,
`numpy` and `opencv-python`, and uses onnxruntime when it is installed; otherwise it runs the file
with `onnx.reference.ReferenceEvaluator`, which is slow on YOLOX-X but needs nothing more. It does
not import `yolox`.

```
python tools/reference/export_yolox_onnx_reference.py DATA_DIR frame1.jpg frame2.jpg
```

`DATA_DIR` holds `yolox_x.onnx` (`--onnx` names another file) and is the folder the test reads from
`SA_YOLOX_DATA_DIR`. The file must publish the nine raw head outputs, NCHW, under the names
`level<l>.classes`, `level<l>.boxes` and `level<l>.objectness`; the script stops with one line on
stderr when one is missing. The export is made outside this repository, from a YOLOX checkpoint,
with `torch.onnx.export` over a wrapper that returns those nine head outputs before any sigmoid or
grid decoding, since the importer reads no constant operand and no spatial `Slice`.

| Argument | Meaning |
| --- | --- |
| `--size HEIGHT WIDTH` | The network input; default 800 1440 |
| `--mean R G B`, `--std R G B` | The normalisation `(byte / 255 - mean) / std`; defaults 0.485 0.456 0.406 and 0.229 0.224 0.225, the values of `applications/examples/yolox_x/model.json` |
| `--score`, `--iou` | The score a detection must exceed and the IoU above which a box of its class is suppressed; defaults 0.1 and 0.7, the task of that model file |

Each image is fitted as YOLOX's `preproc` fits it (top left, padded right and bottom with 114) and
written to `DATA_DIR/references/images/<stem>.png`; the file `yolox_x_onnx.json` beside it holds the
normalisation, the thresholds, the runtime and its version, and per image the rows class, score, x1,
y1, x2, y2 in input pixels. Decoding and per-class suppression are done in the script, with the
semantics of `select_yolox_detections`. The runtime-free parts are tested by
`tools/tests/test_export_yolox_onnx_reference.py`. The exporter exits 1 with one line on stderr on any
failure, 0 otherwise.

## make_caffe_lenet_fixture.py and export_caffe_reference.py

`make_caffe_lenet_fixture.py` writes the fixture of the Caffe importer into
`tests/vision/importers/fixtures/caffe/`: `lenet.prototxt`, the layers of Caffe's `examples/mnist`
LeNet at widths of 4, 8 and 32 channels, and `lenet.caffemodel` with weights drawn from a seeded
generator. The caffemodel is encoded by the protobuf runtime over a descriptor built from the field
numbers of BVLC `caffe.proto`; nothing is compiled and no Caffe source is used.

`export_caffe_reference.py` runs OpenCV's `cv2.dnn.readNetFromCaffe` on that fixture for one fixed
input and writes `lenet.expected.json`: the input, the scores of `ip2` and the probabilities of
`prob`. OpenCV 5 removed the Caffe reader, so the run needs an `opencv-python` 4.x build; the
exporter stops with one line on stderr when `readNetFromCaffe` is missing.

```
python tools/reference/make_caffe_lenet_fixture.py tests/vision/importers/fixtures/caffe
python tools/reference/export_caffe_reference.py tests/vision/importers/fixtures/caffe
```

`tools/tests/test_make_caffe_lenet_fixture.py` and `tools/tests/test_export_caffe_reference.py`
test both; the run under OpenCV is skipped where no 4.x build is installed.

## make_onnx_fixture.py

Writes the fixture of the ONNX importer, `tests/vision/importers/fixtures/onnx/silu_resize.onnx`,
and `silu_resize.expected.json` beside it. The graph is opset 17: a strided `Conv`,
`BatchNormalization`, a `Sigmoid` and `Mul` (SiLU), a nearest `Resize`, a `Concat` with the input,
a 1x1 `Conv` and a `Reshape` to one row. The weights come from a numpy generator seeded with
`--seed`, default 7. The expected output is what `onnx.reference.ReferenceEvaluator` computes on
the fixed input, 0, 1, 2, ... scaled to [0, 1); no number is typed.

```
python tools/reference/make_onnx_fixture.py tests/vision/importers/fixtures/onnx
```

| Argument | Meaning |
| --- | --- |
| `OUTPUT_DIR` | Receives the `.onnx` and the expected JSON; created when absent |
| `--seed N` | Seed of the weights; default 7 |

| File | Contents |
| --- | --- |
| `silu_resize.onnx` | The model, under 2 KB |
| `silu_resize.expected.json` | `input` and `output`, each with `name`, `shape` and `values` in the ONNX layout, `[N, C, H, W]` and `[N, F]` row-major |

The script needs numpy and onnx with `onnx.reference`; on the owner's machine that is the conda
environment `sushiai-yolo26-ref`. It exits 1 with one line on stderr when a package is missing or
the folder cannot be written. `tools/tests/test_make_onnx_fixture.py` tests it and skips where the
packages are absent.

## check_exported_files.py

Reads the files `sushiai export` wrote with the readers of other frameworks, as item 6 of the
round trip in [`docs/design/MODEL_IMPORT/EXPORT.md`](../../docs/design/MODEL_IMPORT/EXPORT.md)
asks. It is run by hand and not in CI, because CI installs none of the readers.

```
sushiai export onnx $IMPORTED/model.json $IMPORTED/weights.sushi --output $EXPORTED
sushiai export weights torch $IMPORTED/model.json $IMPORTED/weights.sushi --output $EXPORTED/model.pth
sushiai export weights safetensors $IMPORTED/model.json $IMPORTED/weights.sushi --output $EXPORTED/model.safetensors
python tools/reference/check_exported_files.py $EXPORTED --expected tests/vision/importers/fixtures/onnx/silu_resize.expected.json
```

Here `IMPORTED` names the folder
`sushiai import onnx tests/vision/importers/fixtures/onnx/silu_resize.onnx` wrote, and
`EXPORTED` names any folder the export may write.

| Argument | Meaning |
| --- | --- |
| `PATHS` | Exported files, or folders whose files are all checked, in name order |
| `--expected FILE` | The input of the `.onnx` and the output it must give, in the format `make_onnx_fixture.py` writes; without it the `.onnx` is only checked |
| `--tolerance X` | The largest difference an output value may have; default 1e-5 |

| Suffix | Reader |
| --- | --- |
| `.onnx` | `onnx.checker.check_model(full_check=True)`, then `onnx.reference.ReferenceEvaluator` on the expected input |
| `.pth`, `.pt` | `torch.load(weights_only=True)` |
| `.safetensors` | `safetensors.numpy.load_file` |
| `.cfg` | `cv2.dnn.readNetFromDarknet`, with the `.weights` of the same stem when it is there; skipped without OpenCV |
| `.prototxt` | `cv2.dnn.readNetFromCaffe`, with the `.caffemodel` of the same stem when it is there; skipped without OpenCV |

The script needs numpy, onnx with `onnx.reference`, torch and safetensors; OpenCV is optional.
It prints one line per file, `read` with what the reader found or `skipped` with the reason, and
exits 1 naming every file a reader refused, a reader that is missing for a file that needs it, or
an output that differs from the expected one by more than the tolerance.

`sushiai inference` prints a report and no tensor, so the ONNX output is compared with the
expected file. For `silu_resize`, that file holds the output the original graph gives under
`ReferenceEvaluator`, and `tests/vision/importers/` checks that SushiAI's forward pass of the
imported model gives the same values.

## export_decoder_reference.py

Writes the reference of `tests/applications/programs/source/test_weights_import/test_decoder_reference.cpp`:
a decoder of two blocks, `D` 16 and a window of 8, built from torch's `TransformerEncoder`
(pre-norm, tanh GELU) with a head tied to the token table. It needs torch, numpy and
safetensors; on the owner's machine that is the conda environment `sushiai-torch-ref`.

```
conda run -n sushiai-torch-ref python tools/reference/export_decoder_reference.py \
    tests/applications/programs/fixtures/decoder_reference
```

It writes the weights before and after one SGD step, the two name maps the import reads, the
block output, the greedy tokens and the loss, and a `MANIFEST.json` with each file's hash. The
files total about 66 KB and are tracked by git. `--seed N` starts the search for a seed whose
greedy choices are all more than 0.02 logits apart; the default 0 gives seed 1.
