# Changelog

## Unreleased

## v0.3.0 — 2026-12-16

- 2026-12-16 — inference: Added the vision inference module, which runs a detection model on one frame and decodes anchor, anchor-free and YOLOX outputs into boxes (`modules/vision/inference/`).
- 2026-12-16 — c_api: Added `SushiAI::vision_c`, a C ABI over the detector, found with `find_package(SushiAI COMPONENTS vision_c)` without SYCL, SushiBLAS or SushiRuntime on the consumer's build (`modules/vision/c_api/`).
- 2026-12-16 — cli: Added `sa package`, `sa build --build-dir` and `sa build --lean`, so a consumer's CLI builds SushiAI as a package with SushiAI's own toolchain (`cli.py`, `cli/sushistack.deps.toml`).
- 2026-12-15 — dependencies: Moved the exact sushicore 0.25.4 pin to `.github/constraints.txt`, read through `PIP_CONSTRAINT`; `cli/pyproject.toml` keeps the lower bound the pin checker requires.
- 2026-12-15 — dependencies: Upgraded SushiBLAS to v0.4.1, which pins the same SushiRuntime v0.8.1, so the Windows CI setup no longer stops on a pin conflict (`cli/sushistack.deps.toml`).
- 2026-12-15 — dependencies: Pinned SushiRuntime v0.8.1, whose CLI starts on sushicore 0.25.1 and later (`cli/sushistack.deps.toml`).
- 2026-12-15 — tooling: Required sushicore 0.25.4, whose unlinked checker leaves Unity projects out (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-15 — tooling: Required sushicore 0.25.3, which reads binary Unity references and FindAssets type filters (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-15 — tooling: Required sushicore 0.25.2, whose unlinked checker keeps each stack's rules in its adapters (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-14 — ci: Pinned the sushicore every CI job installs to 0.25.1 (`.github/constraints.txt`).
- 2026-12-14 — tooling: Required sushicore 0.25.1, whose unlinked checker no longer reports vendored, harness, route and excused files (`cli/pyproject.toml`, `tools/settings.py`).
- 2026-12-14 — ci: Pinned the sushicore every CI job installs to 0.25.0 (`.github/constraints.txt`).
- 2026-12-14 — tooling: Required sushicore 0.25.0, whose `check` runs the unlinked checker (`cli/pyproject.toml`, `tools/settings.py`).
