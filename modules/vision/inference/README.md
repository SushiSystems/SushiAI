# vision/inference

Host-facing vision inference: image preprocessing from arbitrary pixel strides and channel orders,
reusable output readback, detection head decoding, single-compile `DetectionSession` execution and
test-time augmentation.

## Owns

- `FrameView` and `PixelFormat` (`Rgb8`, `Bgr8`) for strided 8-bit frame buffers.
- `ImagePreprocessor` (`resize`, `letterbox`, `darknet_letterbox`, colour-order swap and LUT
  normalisation).
- `HostReadback` for binding device output tensors once and copying them into host buffers:
  pinned memory in one recording when it is given a backend, pageable memory without one.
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

## Test-time augmentation

Each scale of a `TTAConfig` runs plain and, unless `horizontal_flip` is off, mirrored. A view at
scale 1 keeps the model's input size; another scale rounds each side to a multiple of `stride`
(32). Each size is its own compiled step over the one loaded state, so memory grows with the number
of scales, and a model that only reads one size fails at its trace. Views are resized between pixel
centres on the host.

Detected boxes go back to the pixels of the input, one row list per view, and a `BoxMerger` merges
them. Class scores are restored to one map, turned into probabilities and averaged: 1 by 1 for a
classifier, the output map for a dense one.
