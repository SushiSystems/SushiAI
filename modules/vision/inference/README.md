# vision/inference

Host-facing vision inference: image preprocessing from arbitrary pixel strides and channel orders,
reusable output readback, detection head decoding and single-compile `DetectionSession` execution.

## Owns

- `FrameView` and `PixelFormat` (`Rgb8`, `Bgr8`) for strided 8-bit frame buffers.
- `ImagePreprocessor` (`resize`, `letterbox`, `darknet_letterbox`, colour-order swap and LUT
  normalisation).
- `HostReadback` for binding device output tensors once and copying them into reusable host buffers.
- `Detection`, `DetectOptions`, `DetectionDecoder`, `DetectionDecoderRegistry`, and the three
  built-in decoders (`AnchorDetectionDecoder`, `FreeDetectionDecoder`, `YoloxDetectionDecoder`).
- `DetectionSession`, which builds and compiles the forward graph once and runs per-frame detection
  without `Data::Dataset` or `vision/codecs`.

## Depends on

- Public: `config`, `failure`, `shape`, `train`, `vision/detect`, `vision/imaging`, `SushiRuntime::core`, `SushiBLAS::sushiblas`.
- Private: `allocation`, `dtype`, `execution`, `graph`, `io`, `nn`, `profile`, `seam`,
  `vision/registration`, `vision/training`.

## Entry points

- `SushiAI::Vision::Inference::DetectionSession::create`
- `SushiAI::Vision::Inference::DetectionSession::detect`
- `SushiAI::Vision::Inference::register_detection_decoders`
