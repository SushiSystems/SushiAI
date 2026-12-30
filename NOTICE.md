# Notices

SushiAI is Copyright (c) 2026-present Mustafa Garip & Sushi Systems and licensed under the Apache
License 2.0; see `LICENSE`. The material below keeps its own licence.

Every version of SushiAI published under the PolyForm Noncommercial License 1.0.0 is also
licensed, from 2026-11-06 on, under the Apache License 2.0.

Two files of this repository are under the GNU Affero General Public License v3.0, whose text is
`tools/reference/LICENSE-AGPL.txt`: `tools/reference/export_yolo26_reference.py` and
`tools/reference/export_ultralytics_detections.py`. They import Ultralytics and run it. Their own tests
in `tools/tests/` import them; no library, program, C++ test or other script of SushiAI does.

Nothing third-party is vendored or redistributed from this tree: it has no `third_party/` folder,
no fetched source, no binary and no data set. The files of the next section are adapted from
another project. Every component of the section after it is installed on the build machine and
found there.

## Adapted code

| Source | Files | Version | Licence |
| --- | --- | --- | --- |
| Darknet, https://github.com/AlexeyAB/darknet, `src/image.c` and `src/data.c` | `darknet_augment.cpp`, `darknet_letterbox.cpp` and `darknet_resize.cpp` in `modules/vision/imaging/source/` | `59596d7880f6504768df41d6daa586f5cb2b932f` | "YOLO LICENSE", version 2, which places Darknet in the public domain; read from the `LICENSE` file of the repository. Rewritten in C++, on the interfaces of this repository |

## Third-party components

The repository pins no versions. The version column gives the declared range, or the version
installed in the SushiStack workspace on 2026-10-05 where the licence was read from that copy.

| Component | Where | Source | Version | Licence |
| --- | --- | --- | --- | --- |
| nlohmann/json | Found by `modules/core/config/CMakeLists.txt`; included by `modules/core/config/source/value.cpp` alone and compiled into the `sushiai` library | https://github.com/nlohmann/json | no pin; 3.12.0 installed (vcpkg `nlohmann-json`) | MIT, Copyright (c) 2013-2025 Niels Lohmann; read from the vcpkg `copyright` file |
| libjpeg-turbo | Found by `modules/vision/codecs/CMakeLists.txt`; included by that module's sources alone and linked into the `sushiai_vision` library | https://github.com/libjpeg-turbo/libjpeg-turbo | no pin; 3.1.4.1 installed (vcpkg `libjpeg-turbo`) | IJG licence and BSD-3-Clause, with the zlib licence on the SIMD code; read from the vcpkg `copyright` file |
| libpng | Found by `modules/vision/codecs/CMakeLists.txt`; included by that module's sources alone and linked into the `sushiai_vision` library | http://www.libpng.org/pub/png/libpng.html | no pin; 1.6.58 installed (vcpkg `libpng`) | PNG Reference Library License version 2, Copyright (c) 1995-2026 The PNG Reference Library Authors; read from the vcpkg `copyright` file |
| zlib | Not used directly; arrives through libpng | https://zlib.net | no pin; 1.3.2 installed (vcpkg `zlib`) | Zlib, (C) 1995-2026 Jean-loup Gailly and Mark Adler; read from the vcpkg `copyright` file |
| GoogleTest | Found by `tests/CMakeLists.txt`; linked by the test binaries only | https://github.com/google/googletest | no pin; 1.17.0 installed (vcpkg `gtest`) | BSD-3-Clause, Copyright 2008 Google Inc.; read from the vcpkg `copyright` file |
| hwloc | Not used directly; arrives through SushiRuntime (`cmake/Vcpkg.cmake`) | https://github.com/open-mpi/hwloc | no pin; 2.11.2 installed (vcpkg `hwloc`) | BSD-3-Clause; read from the vcpkg `copyright` file |
| typer | `cli/pyproject.toml`, runtime dependency of the `sa` CLI | https://github.com/fastapi/typer | `>=0.12`; 0.20.0 installed | MIT; read from the installed package metadata |
| rich | `cli/pyproject.toml`, runtime dependency of the `sa` CLI | https://github.com/Textualize/rich | `>=13.0`; 15.0.0 installed | MIT; read from the installed package metadata |
| setuptools | `cli/pyproject.toml`, build backend | https://github.com/pypa/setuptools | `>=61.0`; 82.0.1 installed | MIT; read from the installed package metadata |
| pytest | `.github/workflows/ci.yml`, CLI tests only | https://github.com/pytest-dev/pytest | no pin; 9.1.1 installed | MIT; read from the installed package metadata |
| Ultralytics | Imported by the scripts of `tools/reference/`, which run it and write the numbers the reference tests compare with; no build, test or program needs it | https://github.com/ultralytics/ultralytics | commit `ce1399439b93c490b648b55dedd0a6334f0199da` | AGPL-3.0 |
| YOLOX | Imported by the YOLOX scripts of `tools/reference/`, for the same use | https://github.com/Megvii-BaseDetection/YOLOX | 0.3.0 | Apache-2.0; read from the `LICENSE` file of the tag |
| pyflakes | `.github/workflows/ci.yml`, lint step only | https://github.com/PyCQA/pyflakes | no pin | unverified; no copy was installed to read it from |
| SYCL toolchain (SushiSYCL, intel/llvm, AdaptiveCpp or Intel oneAPI DPC++) | Chosen with `sa toolchain` and installed by `sa setup`; used through `cmake/SushiAISyclTarget.cmake` | https://github.com/SushiSystems/SushiSYCL, https://github.com/intel/llvm, https://github.com/AdaptiveCpp/AdaptiveCpp | the versions SushiRuntime and sushicore pin | unverified from this repository; SushiRuntime's `NOTICE.md` is where the runtime's terms are recorded |
| NVIDIA's `ptxas`, libdevice and `cuda.h` (`cuda_nvcc`, `cuda_cudart`) | Downloaded by `sa setup` for `sushisycl` on a machine that compiles for an NVIDIA GPU, and by the SushiSYCL jobs of the CI; not redistributed; sushicore pins both archives | https://developer.download.nvidia.com/compute/cuda/redist/ | 12.9.86, 12.9.79 | NVIDIA's end user licence, which `sa setup` asks for; unverified |

## Sushi Systems modules

| Module | Where | Source | Version | Licence |
| --- | --- | --- | --- | --- |
| SushiRuntime | `cmake/Runtime.cmake`, `cli/sushistack.deps.toml` | https://github.com/SushiSystems/SushiRuntime | the tag and the commit `cli/sushistack.deps.toml` names; a sibling checkout is built in their place | Its own; see that repository's `LICENSE` and `NOTICE.md` |
| SushiBLAS | `cmake/BLAS.cmake`, `cli/sushistack.deps.toml` | https://github.com/SushiSystems/SushiBLAS | the tag and the commit `cli/sushistack.deps.toml` names; a sibling checkout is built in their place | Its own; see that repository's `LICENSE` and `NOTICE.md`, which lists the kernels ported from portBLAS |
| sushicore | `cli/pyproject.toml`, `tools/settings.py` | https://pypi.org/project/sushicore/ | `>=0.32.4` | The licence the installed release carries |

## Earlier versions

No package of SushiAI has been uploaded to PyPI.
The `LICENSE` file changed four times before this one, and each commit stays available under
the licence it carried to anyone who received it then.

| Commits | Dates | Licence in `LICENSE` |
| --- | --- | --- |
| `d45522b` up to, not including, `472ffa3` | 2025-06-08 to 2025-06-23 | CC0 1.0 Universal |
| `472ffa3` up to, not including, `f06c42a` | 2025-06-23 to 2025-07-02 | A text titled "BUSL-1.1 License for SushiAI", Copyright (c) 2025 Mustafa Garip |
| `f06c42a` up to, not including, `7988fd6` | 2025-07-02 to 2026-08-01 | MIT |
| `7988fd6` up to the commit before the one that added this file | 2026-08-01 to 2026-10-05 | Apache License 2.0 |

The CC0, BUSL-1.1 and MIT periods cover the 2025 prototype, which was deleted. Of the files
tracked today only `.gitignore`, `CMakeLists.txt`, `LICENSE` and `README.md` existed at a path
that predates `7988fd6`; everything else was first committed under Apache-2.0. The first commit
that carries this file is the first under the licence above.

From `78b65614` (2026-10-07) up to the commit that added this paragraph, the releases v0.1.0, v0.3.0
and v0.3.1 among them, sixteen units of `modules/vision/detect` were C++ ports of Ultralytics at commit
`ce1399439b93c490b648b55dedd0a6334f0199da`, which is licensed under the AGPL-3.0. Their licence
blocks named the Apache License 2.0 alone, and so did this file. In those commits the AGPL-3.0
covers these units: `average_precision`, `box_format`, `detections_nms`, `detections_topk`,
`ground_truth`, `iou`, `level_rows` and `top_k`, and `anchor_leaves`, `anchors`, `assigner`,
`assigner_config`, `box_coding`, `distribution_expectation`, `distribution_targets` and
`target_leaves` of `free/`. The units in the tree now were written anew, from their interfaces, their
tests and the papers their pages name.

From `ec755121` (2026-10-07) up to the commit that added this paragraph, fifteen units and one function
were written with the source of the same Ultralytics commit open. Take the AGPL-3.0 as covering them
in those commits, although their licence blocks named the Apache License 2.0 alone. The releases v0.1.0,
v0.3.0 and v0.3.1 hold these: `affine`, `boxes`, `dataset_partners`, `flip`, `hsv`, `label_set`, `labels`,
`letterbox`, `mosaic`, `polygon`, `rectangle` and the function `fit_within` of `resize` in
`modules/vision/imaging`, and `shape_ratio_assignment` and `shape_ratio_delta` in
`modules/vision/detect`. No release holds the other two, `full_affine_transform` and
`partner_mixup_transform`.

In the same commits five units were adapted from `yolox/models/yolo_head.py` of YOLOX 0.3.0,
https://github.com/Megvii-BaseDetection/YOLOX, Apache License 2.0, Copyright (c) Megvii Inc.:
`simota_assigner`, `yolox_anchors`, `yolox_decode` and `yolox_target_leaves` in `modules/vision/detect`,
and `yolox_detection_loss` in `modules/vision/training`.

These units were written anew from two pages that state each rule and the paper it comes from,
`docs/design/DATASETS/IMAGING_RULES.md` and `docs/design/VISION/TRAINING_RULES.md`. The author had
neither the source of the two projects nor the earlier files open.
