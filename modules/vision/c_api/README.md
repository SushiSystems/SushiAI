# vision/c_api

Pure-C ABI shared library boundary (`SushiAI::vision_c`) exposing SushiAI vision inference without
SYCL, `SushiBLAS`, `SushiRuntime`, STL or image codec headers.

## Owns

- `<SushiAI/c_api/vision_c.h>`: C99/C++17 public header (`sushiai_abi_version`,
  `sushiai_vision_last_error`, `sushiai_runtime_*`, `sushiai_detector_*`).
- `sushiai_vision_c`: shared library target (`SushiAI::vision_c`) exported in its own CMake
  component (`find_package(SushiAI CONFIG REQUIRED COMPONENTS vision_c)`).

## Depends on

- Public: none (standard `<stddef.h>` and `<stdint.h>` only).
- Private: `dtype`, `execution`, `failure`, `graph`, `vision/inference`.

## Entry points

- `sushiai_abi_version`
- `sushiai_runtime_create` / `sushiai_runtime_destroy`
- `sushiai_detector_create` / `sushiai_detector_detect` / `sushiai_detector_destroy`

## Precision of a detector

`sushiai_detector_options_t::precision` chooses what the forward pass computes in.
`SUSHIAI_PRECISION_FP32` keeps the element type of the model file. `SUSHIAI_PRECISION_FP16` converts a
copy of the weights to half once, while the detector is created, and runs the pass as
`sushiai inference --precision fp16` does. The boxes and scores are float32 in both, and the weight
file is the same. Any other value is `SUSHIAI_VISION_INVALID_ARGUMENT`.

Take the options from `sushiai_detector_options_default()` and change the fields you need.

## ABI versions

| `SUSHIAI_VISION_ABI_VERSION` | First release | Difference |
| --- | --- | --- |
| 1 | v0.3.0 | |
| 2 | v0.6.0 | `sushiai_detector_options_t` ends in `precision` |

A program compiled against one version cannot use a library of another: the options differ in size.
Compare `sushiai_abi_version()` with the constant before any other call.
