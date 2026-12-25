# Build throughput

**Status:** Open — phases 1-5 to be verified
**About:** Single shared-library SYCL device link, SushiBuild adoption, single-pass runtime deployment, shared PCH and host test unity batching
**Modules:** `cmake`

## Problem

SushiAI compiles only 10 SYCL device units in the entire repository (8 library units across
`modules/core/graph` and `modules/core/optim`, plus 2 test units), yet device linking dominates
every build. Existing `.ninja_log` recordings (summing latest recorded durations per edge rather
than a single clean wall run) show:

- **`build/default-debug` (140.8 CPU-min total):** 12 SYCL device links take 3,697.4 s (61.6
  CPU-min, 44% of the build; mean 308.1 s, max 392.8 s in `tests/sushiai_core_tests.exe`), while
  all 10 device compiles take only 3.3 CPU-min combined.
- **`build/default-release` (447.0 CPU-min total):** 13 SYCL device links take 14,588.8 s (243.1
  CPU-min, 54% of the build; mean 1,122.2 s, max 2,561.0 s in `tests/sushiai_language_tests.exe`).
- **`build/pkg-6d92f0255d30` (55.0 CPU-min total):** 2 device links take 619.2 s (`sushiai_import.exe`
  = 410.9 s).

Two root causes multiply that single device link by 12 to 13 executables. First,
`cmake/SushiAIModule.cmake` builds `sushiai`, `sushiai_vision` and `sushiai_language` as `STATIC`
libraries (`add_library(${ARG_NAME} STATIC ${objects})`). Every test executable and application
(`sushiai_core_tests`, `sushiai_vision_tests`, `sushiai_language_tests`, `sushiai_train`,
`sushiai_export`, `sushiai_inference`, `sushiai_import`, `sushiai_demo_mlp`, `sushiai_example`)
therefore re-runs the full SYCL device link over the same 8 object files. Second,
`SushiBLAS::sushiblas` leaks `PUBLIC` device-link options into every consumer, and
`cmake/SushiAIBuildPolicy.cmake` put the device options of `cmake/SushiAISyclTarget.cmake` onto every
target.

Four secondary costs compound host build times: `CMakeLists.txt` still requires CMake 3.20 and
duplicates toolchain, ABI pinning, debug-info and SYCL policy modules instead of
`include(SushiBuild)`; `build/default-debug/CMakeCache.txt` points `build_gate.py` at an installed
`site-packages` copy instead of the workspace `sushicore`; every executable runs a `POST_BUILD`
`vcpkg z-applocal` hook; and 1,275 host compiles (715 host test units = 44.7 CPU-min Debug, 98.4
CPU-min Release) run with zero PCH, zero unity test batching and no `ccache`.

## Solution

Move SushiAI's 8 library device units behind a `SHARED` library boundary so device linking runs
once per build instead of once per executable, adopt `include(SushiBuild)` from `sushicore`, and
accelerate host compiles with shared PCH, unity test batches and single-pass runtime deployment.

- Upgrade `CMakeLists.txt` to CMake 3.29 and `include(SushiBuild)`, deleting duplicated
  local vcpkg, toolchain, ABI-pinning, debug-info and `cmake/SushiAISyclTarget.cmake` policy
  logic. Re-configure on
  the workspace editable `sushicore` so `build_gate.py` matches the rest of the stack.
- Place the 8 library device units (`modules/core/graph/source/lowering/` and
  `modules/core/optim/source/`) into a `SHARED` library (`sushiai_device` or shared `sushiai` core
  DLL) whose `-fsycl` device-link flags stay `PRIVATE`. Host-only executables and tests link the
  import library and consume private-link `SushiBLAS::sushiblas`, eliminating 11 of 12 device links
  (and all 12 once the 2 device test units move their kernel launches into compiled helpers).
- Disable per-target `VCPKG_APPLOCAL_DEPS` and deploy runtime DLLs once per output directory via
  `sushicore`'s single-pass vcpkg runtime helper.
- Apply `REUSE_FROM` donor precompiled headers (`sushiai_test_pch`) across host test targets
  without custom fixture-dir macros (skipping `DEVICE_SOURCES`). Unity batching across host test
  modules is deferred until anonymous-namespace symbol overlaps (detected in 25 of 30 multi-file
  test modules) can be resolved with compiler verification.

## Literature review

- **John Lakos, *Large-Scale C++ Software Design* (Addison-Wesley, 1996).** Physical packaging of
  expensive implementation units behind a shared binary boundary prevents transitive link-cost
  amplification across downstream executables.
- **Intel oneAPI DPC++ / SYCL Shared Library Packaging.** Linking device bitcode once into a shared
  library lets downstream executables bind via a standard host import library without invoking
  `sycl-post-link` or `ptxas`.
- **CMake `target_precompile_headers` (`REUSE_FROM`) and `UNITY_BUILD`**
  ([cmake.org](https://cmake.org/cmake/help/latest/command/target_precompile_headers.html)). Taken:
  reused PCH donors and host-only test batching.

## Design

### SOLID boundaries

- **Single Responsibility & Link Isolation (shared device boundary).** Only 8 of 649 library `.cpp`
  files compile SYCL kernels: 5 lowering files in `modules/core/graph` (`elementwise.cpp`,
  `fused.cpp`, `loss.cpp`, `mask.cpp` and its sibling lowering unit) and 3 optimizer files in
  `modules/core/optim` (`adamw.cpp`, `gradient_clip.cpp`, `sgd.cpp`). Moving them behind one
  `SHARED` library boundary isolates the single reason to run a SYCL device link. Every other module
  and executable stays pure host code that links an import library.
- **Interface Segregation (`SushiAI::vision_c` and host consumers).** `sushiai_vision_c` already
  demonstrates a clean shared boundary in `cmake/SushiAIModule.cmake`; extending that shared-library
  model to the device-owning core prevents SYCL link flags from leaking into C-ABI tests, CLI apps
  and domain test binaries.
- **Dependency Inversion (`include(SushiBuild)`).** `cmake/SushiAIBuildPolicy.cmake` puts no device
  option onto a target and delegates toolchain, LLD linking,
  ABI pinning, `-gline-tables-only`, PCH, unity tests and SYCL targeting to `sushicore`.
- **Clean test device seam.** The 2 test files listed under `DEVICE_SOURCES`
  (`tests/core/eager/CMakeLists.txt` and `tests/layers/umbrella/CMakeLists.txt`) either stay as the
  only two test binaries carrying a tiny device pass or delegate their smoke kernels through the
  shared device library so every test executable links host-only.

### Expected link reduction (to be verified by measurement)

Replacing 12–13 static-archive device links with 1 shared-library device link removes ~90% of
SushiAI's link CPU time (~55 CPU-min in Debug, ~220 CPU-min in Release) before any host PCH or
unity gains are counted. Exact before/after numbers will be recorded with `sa build --report` on
`build/default-debug` once approved.

### Alternatives set aside

- **Keeping `sushiai` static and reducing `-fsycl-max-parallel-link-jobs`.** Rejected because tuning
  link jobs does not stop 13 executables from re-running `sycl-post-link` and `ptxas` over the same
  8 device objects.
- **Converting every module into its own shared library.** Rejected because only 2 modules contain
  device units; one shared device library (or one shared `sushiai` core library) gives the full
  device-link savings with minimal Windows `dllexport` surface.

### The shared boundary

`cmake/SushiAIModule.cmake` builds `sushiai_device`, a shared library of the device units of
`modules/core/device_kernels` alone, and the `sushiai` core library stays static. The device
library exports its launch functions through `SA_DEVICE_API`, which keeps the export surface to
the launchers and leaves every host type out of it.

### One choice of toolchain

`sa toolchain <name>` chooses the SYCL toolchain, and the SushiRuntime and SushiBLAS packages below are
built on the same one. sushicore's
[SYCL_TOOLCHAINS](https://github.com/SushiSystems/SushiCore/blob/main/docs/design/SYCL_TOOLCHAINS/README.md) designs that one choice for the whole build. Each toolchain has a tree of its own,
such as `build/sushisycl-debug`.

`sushiai_apply_sycl()` is a call of sushicore's `sushi_sycl_target()` with the options of
`SushiBLAS::device_code` and, on a toolchain that takes its devices from a variable, the list
`SushiBLAS_SYCL_TARGETS` of SushiBLAS's package. So SushiAI's kernels compile for the devices SushiBLAS's
do, and `cmake/` names no toolchain. `SushiAITestProgram.cmake` asks `sushi_sycl_per_source()` before it
shares a precompiled header between the host units of test programs.

Files: `cmake/SushiAISyclTarget.cmake`, `cli/sushiai/services/build_trees.py` (the tree of a toolchain),
`cli/tests/test_sycl_policy.py` (a library, a target with a kernel and one without, configured on each
toolchain).

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | Adopt `include(SushiBuild)` on CMake 3.29, unify the workspace `sushicore` launcher and consume private-link SushiBLAS. Done when: the tree configures with no local copy of the toolchain and ABI policy | built |
| 2 | Move the library's SYCL device units into a shared library. Done when: one build runs one library device link, whatever the number of executables | built |
| 3 | Single-pass `SushiVcpkgRuntime` staging in place of per-executable `z-applocal` hooks. Done when: each output directory receives the runtime libraries once | built |
| 4 | Reused precompiled headers and unity batching across host library and test targets. Done when: `sa build --report` shows both and their before and after build times | building |
| 5 | Take the SYCL toolchain from sushicore's one choice: sa toolchain, and sushi_sycl_target() in place of SA_SYCL_PER_SOURCE. Done when: cmake/ names no toolchain, and the CLI tests configure intel-llvm and sushisycl | verified |

## Open questions

- **The two device test sources.** Decide whether `test_region_executor.cpp` and
  `test_engine_smoke.cpp` keep a narrow test device link or invoke a compiled smoke kernel exported
  by the shared device library so zero test executables device-link.
