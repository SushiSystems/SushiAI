# cli/tests

The pytest suite of the `sa` CLI. Run it from `cli/` with `python -m pytest -q`. The sections
below hold the reasoning that the test files cite.

## conftest.py

`sushiai` imports `sushicore`, the shared core underneath every Sushi CLI, at module load,
so the suite cannot be collected without it.

These tests once ran against a hand-written stub of that package. The stub was a liability
in two ways. It had to grow every time sushicore did, and a test could end up pinning the
imitation and not the contract; one of them asserted on an attribute only the fake had.
sushicore ships inside the SushiStack repository, so the real package is reachable, either
installed in the environment or in a checkout next door, and the tests use it.

## test_console_lazy.py

`console.py` once built the console at import time. That called `config_dir()`, which
called `find_project_root()`, which raised `SystemExit` outside a checkout. `cli.py` imports
the console transitively, so every `sa` invocation died with "Not inside a SushiAI project",
including `sa --help`, which Typer can answer with no project.

Four of the five CLIs fixed this independently and sushiengine's copy never did, so
`se --help` outside a checkout failed for as long as the copies existed. The lifecycle lives
in `sushicore.cli_console.LazyConsole`. These tests pin that this CLI is wired to it, which
a shared implementation cannot check on its own.

The tests build a holder with `make_console_holder` over a temporary directory, so none reloads
the module or reads the working directory.

In `test_output_helper_falls_back_outside_project`, no project means there are no config
files to layer, and the helper must still not crash.

## test_demo.py

This file is not pure logic. It shells out to the installed `sa` and to a real build tree,
because what needs guarding is the whole path from the CLI through the demo binary to the
printed contract. A demo nobody runs stops being true, and this one's output is quoted in
`docs/README.md`.

They read the programs of the default tree, `checkout_cli.K_DEFAULT_TREE`, and skip when it
is absent. The tests run this checkout's CLI through `checkout_cli.run_cli`, which starts
`python -m sushiai` with `cli/` first on `PYTHONPATH`, so no `sa` on PATH takes part. They
skip, and do not fail, when the tree has not been built, which is the state of a clean
checkout. The C++ suite pins the same claim where it always
runs: the `Medium_Demo.MLPRunsAndReportsOneCompile` entry in `tests/CMakeLists.txt`.

`REPO_ROOT` is two parents above the file: `cli/tests/test_demo.py`, `cli/tests`, `cli`,
then the repository root.

The demo prints the compile count twice, once in the run report and once in the banner.
`_COMPILE_ONCE` accepts either match; what matters is that the number is 1.

`_DEMO_ARGS` is deliberately tiny: two steps on the synthetic fallback. `--mnist-dir` points
at a directory that cannot exist, so the fallback is the path under test whether or not the
developer has MNIST downloaded.

`sa demo mlp` forwards its arguments verbatim, so a flag the demo grew is reachable only if
nothing in the CLI swallows it. `_PRECISION_CASES` is the cheapest way to see that: fp32
must report no conversions and mixed must report some, from the same command line, through
the same forwarding. The compile-once contract holds in both modes, which is why mixed
precision lives in the graph and is not a per-step dtype switch.

`test_sa_demo_mlp_loss_scale_flag_is_forwarded_and_reported` is the same forwarding check for
`--loss-scale`, and `test_sa_demo_mlp_loss_scale_by_a_power_of_two_changes_no_fp32_number`
asserts the one thing about the flag worth asserting through the CLI: a dyadic scale is exact, so a scaled fp32 run must report the same loss as an
unscaled one to the last printed digit. A rounding anywhere in the scale and unscale round
trip would move that digit.

`--activation` picks between two model types, so the demo instantiates a different template
for each. That makes "the flag reached the demo" and "the right model was built" the same
question, and the fusion report answers it: ReLU folds as `gemm+bias+relu` and GELU as
`gemm+bias+gelu`. The second form exists only because its epilogue spills the pre-activation
its gradient reads.

## test_memory_limit.py

The cases pin the order the ceiling is resolved in (the flag, the variable, half of the
machine), that 0 and a machine of unknown size give none, and both refusals. They call
`resolve_limit_bytes` with values of their own, so none of them caps the test process.
That a ceiling stops a real program is seen by running one: `sa run sushiai_vision_tests`
over the full YOLOv3 training case ends in `out_of_memory` at 7.6 GB on the machine of
15 GB.

## test_suites.py

`sa test` maps every suite to a `ctest -L` regex through `_SUITE_LABEL_REGEX`, with two
deliberate exceptions: `all` selects no label and `package` runs no ctest. Both are absent
from the mapping, so both depend on `test()` branching before it indexes the mapping. A
missing branch is a `KeyError` at the moment the user runs the command, and these tests
exist to prevent it.

The file mirrors `sushiblas/cli/tests/test_suites.py`, for the same reason
`sa test --label package` mirrors `sb test --suite package`.

In `test_toolchain_args_exclude_what_each_configure_sets_for_itself` the configuration is an
offline Windows config with every optional host tool set, so the assertion sees a long flag
list.

## test_export.py

These tests run this checkout's CLI as `test_import.py` does, and skip unless both
`sushiai_import` and `sushiai_export` are in the build tree. Each one imports a model first:
a small `.cfg` without weights, or the ONNX fixture under `tests/vision/importers/fixtures/onnx/`
with its weights. It then exports that model and imports the written file back, so every usage
line of `sushiai export` has a case that ends in a file the importer accepts. The bytes are
compared by the C++ tests in `tests/applications/programs/source/test_model_export.cpp`, not here.

## test_import.py

These tests run this checkout's CLI through `checkout_cli.run_cli`, as `test_train.py` does,
and skip when `sushiai_import` is not in the build tree. They write a `.cfg` of 36 lines into
pytest's temporary folder and import it without weights, so they need no reference data and
no engine.

The last step of the chain is the one a person meets: `sushiai train` on the written
`train.json` has to stop at the `data` key. `test_train_refuses_the_imported_file_until_its_data_is_filled`
pins that the message names the key; the wording belongs to `Config::parse_train`.

## test_tokenize.py

These tests run this checkout's CLI through `checkout_cli.run_cli`, as `test_import.py` does,
and skip when `sushiai_tokenize` is not in the build tree. They write a corpus of 1150 bytes
into pytest's temporary folder and ask for a vocabulary of 260 tokens, which is the 256 bytes,
end-of-text and three merges, so a run takes no engine and no reference data.

`test_tokenize_encode_writes_one_id_per_token_it_reports` reads the token count from the
report and checks the size of the file against it: 24 bytes of header and four bytes per id,
the layout `modules/language/datasets/README.md` states. The byte layout itself is pinned by
the unit tests of that module.

## test_train.py

Like `test_demo.py`, these tests shell out to the installed CLI and a real build tree. What
needs guarding is the whole path from the CLI through the app binary to the printed
contract, and no in-process test can see it.

The argument surface is deliberately not checked. Both commands forward verbatim, so
restating their arguments in Typer would give two places to change and one to forget. The
diagnostics come from the C++ side, and this file asserts that they reach the caller intact.

The tests run this checkout's CLI through `checkout_cli.run_cli` and skip, and do not fail,
when the tree has not been built. CTest pins the same claims where they always run: the two `Medium_App.*`
entries in `tests/applications/programs/CMakeLists.txt`.

`_TRAIN_CONFIG` is generated by `tests/applications/programs/CMakeLists.txt` into the build
tree. A `train.json`'s relative paths resolve against its own directory, and a committed one
would write its checkpoint into the source tree.

`_run` states the encoding and does not leave it to the locale. The CLI's help screen is
rendered by Rich and carries box-drawing characters, which a cp1252 default cannot decode.
The failure is not an exception the caller sees; `stdout` silently comes back as `None`.

`test_sushiai_inference_loads_the_checkpoint_train_wrote` runs the training command itself
before it runs inference. The training test is what writes the checkpoint, and running it
again removes the dependence on pytest's collection order.

## test_cli.py, profiling

`test_train_forwards_profile` runs `sa train` and `sa inference` through recorded tools with
`--profile profile.json` before and after the positional arguments. It asserts that the
program receives the line unchanged, because both commands forward verbatim and the flag belongs
to the program.

`test_profile_runs_sp` puts a program named `sp` on a temporary `PATH`, so it needs no real
`sp`. It asserts that `sa profile record show run.sprec.json` runs
`sp record show run.sprec.json` from the project root and returns the exit code of `sp`.
`test_profile_without_sp_says_to_install_it` empties `PATH` and asserts an exit code of
1 and an error line that names SushiProfiler.

## test_run.py

`sa run --pick` offers the registered examples and not every program of the tree. The listing
is `sushicore.discovery`'s and is tested there; what this CLI can break is passing the example
catalog and the `--all` flag. The tests build a checkout with one registered example beside a
second built program, and pin both ends: a pick numbers the example alone, and a pick with
`--all` reaches the second program.

## test_sycl_policy.py

`cmake/SushiAISyclTarget.cmake` decides which units compile for the device and what a binary links. The
tests configure a shared library, a target with a kernel and one without on each SYCL toolchain, in a
project that enables no language, with a compiler that is a path and packages that record how
`add_sycl_to_target()` was called. So the four toolchains run on every machine, and a function sushicore
renames fails here and not in the next build.

## test_sycl_jit_cache.py

An empty environment gets the persistent SYCL cache in the build tree, and a cache the
environment already names is kept.

## test_package.py

Checks that `sa package` is registered with the options a consumer's CLI passes, and that
`sa build --build-dir` and `sa build --lean` reach the configure.
