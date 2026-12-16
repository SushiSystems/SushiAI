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
- Private: `sushiai_vision`, `sushiai`.

## Entry points

- `sushiai_abi_version`
- `sushiai_runtime_create` / `sushiai_runtime_destroy`
- `sushiai_detector_create` / `sushiai_detector_detect` / `sushiai_detector_destroy`
