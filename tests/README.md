# tests

The tests mirror the source. The test of a public header
`modules/<tier>/<module>/include/SushiAI/.../<name>.hpp` is
`tests/<tier>/<module>/.../test_<name>.cpp`. The test of a header under
`applications/<app>/<path>/` is `tests/applications/<app>/<path>/test_<name>.cpp`. A unit whose
tests do not fit one file keeps them in a folder named like that file, such as
`tests/layers/train/test_trainer/`, one file per behaviour.

## Programs

Each module with tests builds an object library through `sushiai_add_test_program`
(`cmake/SushiAITestProgram.cmake`), and `sushiai_add_tier_test_programs` links the libraries of a
tier into `sushiai_<tier>_tests`; a program repeats the device link of the library, so one
program per tier pays it once. An application builds `sushiai_<app>_tests`. Run one through the
CLI, for example `sa run sushiai_core_tests -- --gtest_filter=Small_Ir.*`.

A case's suite prefix gives its size, which is its ctest label and sets its timeout per case:
`Small_` is `small` (1 s), `Medium_` is `medium` (10 s) and `Large_` is `large` (120 s), as in
`cli/tests/conftest.py`. A small case uses one process and no device, a medium one a CPU SYCL device,
threads or files, and a large one a real GPU or a run longer than medium allows. A suite without one
of these prefixes fails the configure. The ctest timeout of a shard only detects a hang; "Shards"
below says how it is made up. The limit a case is
held to is the budget of the time reader of the sushicore package: 0.1 s for a `small` case and 5 s for a
`medium` case after the shared fixture. The cases of a size named in `SUSHIAI_QUARANTINED_TESTS` run
in a test of their own with the label `quarantined` beside the size.

### Shards

A case run in a process of its own pays the process and runtime start-up, which was most of a
small case's 55 ms. The cmake file registers the cases of a program in shards instead: per
program and per size, N CTest tests named `<program>.<size>_shard_<i>of<N>`, each running the
program with `--gtest_filter=<prefix>*:*/<prefix>*` (without the quarantined cases),
`GTEST_TOTAL_SHARDS=N` and `GTEST_SHARD_INDEX=i`. GoogleTest splits the filtered cases between the
shards, so every case runs in exactly one. N is the case count of the size divided by the cases
one shard holds, rounded up and at least 1: `SUSHIAI_SHARD_CASES_SMALL` (300), `_MEDIUM` (25) and
`_LARGE` (1), each with its reason in the cmake file. The count comes from the `TEST`, `TEST_F`,
`TEST_P`, `TYPED_TEST` and `TYPED_TEST_P` declarations in the program's sources, so a
parametrised suite counts once and N is a floor.

A shard's timeout is the size's timeout times the cases it holds, four times that under a
sanitizer. A `medium` or `large` shard gets ten minutes on top (`SUSHIAI_KERNEL_COMPILE_SECONDS`): a
CPU device compiles each kernel in the process that first runs it, and with an empty kernel cache
one shard may compile them all. A case that ran over its budget for that reason is run again alone,
with its kernels in the cache.

Each shard writes its cases to `test_results/gtest/<shard>.xml` in the build tree.
The time reader reads those files with `--cases <folder>`, so the per-case limits apply to
a case in a shard; the shard's own CTest entry has no size and counts nowhere. `GTEST_SHUFFLE`
and `GTEST_RANDOM_SEED` of the calling environment reach every shard, and a death test's child
process runs outside the sharding. No program needs a process per case, and nothing registers
`RESOURCE_GROUPS` yet.

The code the tests of several modules share lives in internal modules, such as
`modules/core/engine_fixture/`, which holds `main()`. They are never installed. Each one's README
says what it holds.

The helpers that only tests use, such as image builders and the name of a test row, are headers
under `tests/support/`, included as `<support/<name>.hpp>`; its README has one row per header.

## Fixtures and environment

A program defines `SA_TEST_FIXTURE_DIR` as the `fixtures/` folder beside its `CMakeLists.txt`
and `SA_REPOSITORY_ROOT` as the root of the repository. The YOLO26 reference tensors are not
committed. `tools/reference/export_yolo26_reference.py` writes them into the fixture folders of
`tests/layers/nn/`, `tests/vision/detect/` and `tests/vision/registration/`, and a case whose
file is absent reports itself skipped.

The Darknet cases of `sushiai_vision_tests` read their dumps from
`SA_REFERENCE_DATA_DIR`. The training cases of the full YOLOv3, YOLOv4 and YOLOv7 models need
several gigabytes of device memory.

These Darknet parity suites are the one exception to rule 4 of the `testing` skill, which bars a
file outside the repository. The owner ruled it on 2026-10-19: the weights, the cfg files and the
reference tensors stay outside, none of them is committed, not even the tiny models' part. A case
whose file is absent is reported skipped by name and never counted as passed. The folder layout
and the Darknet commit the dumps come from are in section 6 of
[the Darknet plan's spec](../docs/agent/2026_10_09_DARKNET_YOLO/SPEC.md). Any other suite that
reads a file outside the repository is a defect.

## The SaTest alias

Inside a `TEST_F` body the fixture's base class injects the name `Test`, so `Test` alone resolves
to `::testing::Test`. A file that uses `TEST_F` declares `namespace SaTest = SushiAI::Test` to
reach the helpers in `SushiAI::Test`.
