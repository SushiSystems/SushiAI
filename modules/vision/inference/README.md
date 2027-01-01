# vision/inference

Host-facing vision inference: image preprocessing from arbitrary pixel strides and channel orders,
reusable output readback, detection head decoding, single-compile `DetectionSession` execution and
test-time augmentation.

## Owns

- `FrameView` and `PixelFormat` (`Rgb8`, `Bgr8`) for strided 8-bit frame buffers.
- `ImagePreprocessor` (`resize`, `letterbox`, `darknet_letterbox`, colour-order swap and LUT
  normalisation).
- `HostReadback` for binding float32 and INT64 output tensors once and copying them into host
  buffers: pinned memory in one recording when it is given a backend, pageable memory without one.
- `Detection`, `DetectOptions`, `DetectionDecoder`, `DetectionDecoderRegistry`, and the three
  built-in decoders (`AnchorDetectionDecoder`, `FreeDetectionDecoder`, `YoloxDetectionDecoder`).
- `DetectionSession`, which builds and compiles the forward graph once and runs per-frame detection
  without `Data::Dataset` or `vision/codecs`.
- Test-time augmentation: `TTAConfig` and the view sizes, the host transforms into a view and back,
  the `ViewDetector` and `ViewScorer` interfaces with their step-backed kinds, and
  `detect_with_views` and `score_with_views`.

## Depends on

- Public: `config`, `execution`, `failure`, `nn`, `shape`, `train`, `vision/detect`,
  `vision/imaging`, `SushiRuntime::core`, `SushiBLAS::sushiblas`.
- Private: `allocation`, `dtype`, `graph`, `io`, `profile`, `seam`, `vision/registration`,
  `vision/training`.

## Entry points

- `SushiAI::Vision::Inference::DetectionSession::create`
- `SushiAI::Vision::Inference::DetectionSession::detect`
- `SushiAI::Vision::Inference::register_detection_decoders`
- `SushiAI::Vision::Inference::make_step_view_detector`, `make_step_view_scorer`
- `SushiAI::Vision::Inference::detect_with_views`, `score_with_views`

## Where a detection is decoded

A `DetectionDecoder` has two halves. `make_output_stage` returns a `Train::OutputStage`, which the
trace appends to the model through `GraphOptions::output_stage`: the step then publishes decoded boxes
in place of the raw head. `bind` and `decode_raw` read what that stage published. A step traced without
the stage of its family is refused by `bind`, because the names it looks for are absent.

| Family | The device writes | The host does |
| --- | --- | --- |
| `anchor_detection` | Per anchor slot of each head: boxes, every class score, the best score | Takes each class above the floor, suppresses |
| `anchor_free_detection`, one-to-many | Per level: boxes, the best class of each anchor and its logit | Takes the anchors above the floor, suppresses |
| `anchor_free_detection`, one-to-one | Boxes per level, the best 300 anchors of an image and their class logits | Takes each class above the floor, keeps the best rows |
| `yolox_detection` | Per level: boxes, the best class of each cell, its score times the objectness | Takes the cells above the floor, suppresses |

Boxes are centre x, centre y, width and height in pixels of the input. The decode runs in float32 under
every precision policy. A one-to-one head refuses more than 300 detections an image, the rows its stage
chooses. An anchor-free decode returns `InvalidDescription` for a box or a class logit that is not
finite. Suppression runs on the host in every family.

## Test-time augmentation

Each scale of a `TTAConfig` runs plain and, unless `horizontal_flip` is off, mirrored. A view at
scale 1 keeps the model's input size; another scale rounds each side to a multiple of `stride`
(32). Each size is its own compiled step over the one loaded state, so memory grows with the number
of scales, and a model that only reads one size fails at its trace. Views are resized between pixel
centres on the host.

Detected boxes go back to the pixels of the input, one row list per view, and a `BoxMerger` merges
them. Class scores are restored to one map, turned into probabilities and averaged: 1 by 1 for a
classifier, the output map for a dense one.
