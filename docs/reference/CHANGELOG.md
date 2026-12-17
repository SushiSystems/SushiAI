# Changelog

## Unreleased

- 2026-12-17 — cmake: Adopted `SushiBuild`, moved the eight SYCL kernel units into `sushiai_device_kernels`, added donor PCH and runtime staging, and removed obsolete shims; not built yet (`docs/design/BUILD_THROUGHPUT/README.md`).
- 2026-12-17 — cli: Moved distributed builds to a build tree of their own, selected with the same flag in every command that reads a tree (`cli/`).
- 2026-12-17 — cli: Raised sushicore to 0.25.8 with the other repositories of the stack (`cli/pyproject.toml`).
- 2026-12-17 — cli: Raised sushicore to 0.25.7, the first release that carries `sa map` (`cli/pyproject.toml`).
- 2026-12-17 — cli: Added `sa map`, which opens a zoomable map of the repository's modules and answers who depends on whom (`cli/`).
- 2026-12-17 — tests: Fixed checkpoint tests failing at random on Windows, where parallel rows wrote one temporary file (`tests/layers/io/test_run_checkpoint.cpp`).
- 2026-12-17 — inference: Folded batch normalisations into their convolutions in a detection session, which cuts YOLOX-X model time by about 25% on an RTX 3080 Ti (`modules/layers/nn/source/norm_fold.cpp`).
- 2026-12-17 — tests: Fixed a death test exceeding its time limit on the Linux runner by dropping a training step it did not need (`tests/layers/train/test_trainer/test_fused_optimizer.cpp`).
- 2026-12-17 — deps: Raised SushiBLAS to v0.4.2, which fixes the `llvm-spirv` failure that stopped its Windows build (`cli/sushistack.deps.toml`).
- 2026-12-17 — packaging: Fixed a consumer package running on the CPU on a machine with an NVIDIA GPU: it now ships what the CUDA adapter imports from the compiler (`cmake/SushiAIInstallRuntimeLibraries.cmake`).
- 2026-12-17 — cli: Raised sushicore to 0.25.6, so a download `sa setup` refuses no longer breaks the next run on Windows (`cli/pyproject.toml`).
- 2026-12-17 — packaging: Added `sushiai_import`, its model files and the shared libraries SushiAI loads to a consumer package, so a C API consumer runs from the package alone (`cmake/SushiAIConsumerRuntime.cmake`).
- 2026-12-17 — tests: Fixed the ThreadSanitizer lane timing out on a slow runner: CTest timeouts scale with the sanitizer, and the inference test takes its checkpoint from a CTest fixture (`cmake/SushiAISanitizers.cmake`).
## v0.3.1 — 2026-12-16

- 2026-12-16 — deps: Fixed the SushiRuntime v0.8.1 pin, which named the v0.8.0 commit and made `sa setup` refuse on a machine without a checkout (`cli/sushistack.deps.toml`).
