# cli

The `sa` command line interface: the Python package `sushiai` and its tests.
[`docs/guides/CLI_GUIDE.md`](../docs/guides/CLI_GUIDE.md) is the user's guide to the
commands. This file holds the reasoning that the source files cite; the tests have their own
in [`tests/README.md`](tests/README.md).

## config.py

Configuration is layered, low to high: built-in defaults, `config.toml`,
`config.local.toml`, then `SA_*` environment variables.

SushiAI is a head of the stack, like SushiEngine. Unlike SushiEngine it depends on two
siblings directly, SushiRuntime and SushiBLAS, so each gets its own resolved directory.

Locating the project and layering the files is the job of
`sushicore.module_config.ModuleConfig`. Choosing the SYCL toolchain and finding it and vcpkg in the
shared dependency tree is the job of `sushicore.stack_config.StackConfig`. What is left in
`config.py` is SushiAI's own: its identity and the siblings it builds against.

`PROFILE` states once how SushiAI describes itself to the shared machinery. Config loading,
the console, executable discovery and diagnostics all read it, so they cannot disagree about
what this module is.

`SUSHIRUNTIME_DIR` and `SUSHIBLAS_DIR` carry no `SA_` prefix. They name the same checkouts
for every CLI that builds against them, so `sa` must read the variables those CLIs read.

`_ENV_OVERRIDES` maps each field to its environment variable and is derived from the
profile's prefix. It is a module attribute because `sa config` reports which values came
from the environment and needs the reverse map.

`sushiruntime_dir` and `sushiblas_dir` name the checkouts the packages of those libraries are
built from. sushicore reads every `<name>_dir` field for this; an empty one means the sibling
checkout or the copy `sa setup` fetches. Neither reaches CMake: the root `CMakeLists.txt` takes
each library as a package through `find_package`, and `services/library_packages.py` supplies it.

## console.py

The module is a thin wrapper around `sushicore`. The theme, icon and renderer logic and the
`[cli]` config schema live there and are shared with every other Sushi CLI; sushicore's
README says how to change colours.

`sushicore.cli_console.LazyConsole` builds the console on first use. Constructing it needs
this repository's `cli/` directory, and locating that directory fails outside a checkout.
Building at import time would make every `sa` invocation abort with "Not inside a SushiAI
project", including `sa --help`, which Typer can serve with no project at all.

`make_console_holder(config_dir_of)` makes that holder over any directory resolver. The module builds
its own with this repository's `config_dir`; a test builds one over a temporary directory.

`__getattr__` is the PEP 562 module hook. Attributes resolve on first access, so importing
the module never touches the filesystem or the project layout.

## env.py

A parent process cannot `call vcvars64.bat` and inherit the result, so the shell runs as a
child and its environment is dumped. `sushicore.build_env` holds the mechanism and the
cache.

SushiAI adds nothing to what the chosen toolchain and MSVC need, so its environment work is what
`sushicore.build_env.StackBuildEnv` does: run the toolchain's script or MSVC's, and put the
toolchain's folders on the search path. The sibling checkouts in the cache key come from
`PROFILE` and are not listed a second time.

## The kernel cache

Every binary `sa` runs gets `SYCL_CACHE_PERSISTENT=1` and `SYCL_CACHE_DIR` pointing at
`sycl_cache/` of its build tree, so the SYCL runtime compiles a kernel from SPIR-V once per
tree, not once per process. `sushicore.sycl_jit_cache` sets both and keeps a value the
environment already has.

## memory_limit.py

`sa test` and `sa run` put the CLI process into a Windows job object whose committed memory
is capped, before they start anything. A child inherits the job, so the ceiling covers a
test binary and whatever it starts. A program that reaches it has its next allocation
refused: SushiBLAS reports the size, the step returns `out_of_memory`, and the test fails
by name. Without the ceiling the same program fills the page file and the machine stops
answering, which is what a training step of the full YOLOv3 did on 2026-10-11 on a machine
of 15 GB.

The ceiling is `--memory-limit GB`, else `SA_MEMORY_LIMIT_GB`, else half of the physical
memory; 0 applies none. `resolve_limit_bytes` decides it from values it is handed and
`apply_limit` enforces it, so the first has tests that need no operating system.

On a platform other than Windows `apply_limit` applies nothing and returns False. An
address-space limit is the mechanism at hand there, and it counts what a device runtime
reserves and never commits, so it would refuse programs that fit. `sushiai train` and the
other program commands run without a ceiling: their memory is the user's to size.

## services/diag.py

`sa config` and `sa env` are read-only troubleshooting. When a build picks the wrong
compiler or a path looks off, `sa config` answers what the CLI resolved and where each value
came from, and `sa env` answers which environment cmake and ctest run under.

Both commands are `sushicore.diag.Diagnostics`. `diag.py` supplies the three things that are
SushiAI's: its profile, its config module and how it finds its build environment.

## services/discovery.py

The walk over the build tree is shared; see `sushicore.discovery.ExecutableIndex`. The
module contributes only the directories to prune, and it does not spell them out either.
They are the sibling checkouts `PROFILE` already names, so that a sibling's build tree under
this repository is never offered as SushiAI's own executable.

## services/library_packages.py

A thin adapter over sushicore's `sushi_packages`. `resolve` returns a built package of SushiLog,
SushiProfiler, SushiRuntime and SushiBLAS, building a missing one once with the compiler of the
build. `K_PACKAGE_RULES` is sushicore's `PackageRules` with the names of the four libraries, and the
rules themselves are sushicore's. `--distributed` and `--runs-on any-machine` become the same options of
the SushiRuntime and SushiBLAS packages. A `--sanitize thread` tree has all four built with
ThreadSanitizer, which SushiLog, SushiProfiler and SushiBLAS take as `--sanitize thread` and
SushiRuntime as `--type tsan`. `package_options` adds the list of device targets, which SushiAI alone
hands on. `build` writes the run-time folders of the packages through `K_RUN_DIRS` to
`.sushiai_package_dirs.json` in its tree, and `test`, `run`, `train`, `inference`
and the demos prepend them to the library search path through `run_environment`, without resolving
again. The package suite resolves once more, because its consumer needs the folders as
`-D<Package>_DIR`; on Windows the consumer runs without them on `PATH`.

## services/toolbox.py

A `Toolbox` holds what a service reaches the outside through: the console, the process runner, the
CMake driver and the two sources of configuration, `load_config` and `load_build_env`. The functions
of the modules below that run something take one as their first argument, and none holds a
module-level runner, driver or console. `default_toolbox()` builds the real one on first
use, so importing touches no filesystem. The commands in `cli.py` read it from the Click context
object with `_toolbox()` and fall back to the real one, so `sa` sets none while a test
hands `CliRunner().invoke(app, args, obj=toolbox)` a toolbox over `sushicore.proc_memory.RecordingRunner`
and `sushicore.console_memory.RecordingConsole`. `sa test --cli` starts pytest through the runner too,
which prints the command line.

## services/profiler.py

`sa profile <args>` runs `sp <args>` from the project root and returns its exit code. `sp` is
SushiProfiler's own command line, which reads the records `sa train --profile` and
`sa inference --profile` write, so SushiAI repeats none of its commands. The arguments are
forwarded verbatim, `--help` included. When `sp` is not on the path the command prints one error
line that names SushiProfiler and where to get it, and returns 1.

## One module per command

| Module | Holds |
| --- | --- |
| `services/build.py`, `build_request.py` | `sa build`: refuse an unfit tree, choose the packages, configure, compile, report; what one build was asked for |
| `services/testing.py`, `suite.py` | `sa test` and what each `--label` selects |
| `services/package_check.py`, `consumer_libraries.py` | `sa test --label package`: the install, the consumer and its libraries |
| `services/run.py`, `demo.py` | `sa run`, the commands that forward to one program, and the demos |
| `services/api_docs.py`, `clean_target.py` | The Doxygen run; what `sa clean` acts on |
| `services/configure_arguments.py`, `caller_defines.py` | The cmake flags of SushiAI's configure and of the consumer's; the `-D` entries of `sa build` |
| `services/build_type.py`, `built_tree.py`, `memory_ceiling.py` | The build types, a tree that exists with the environment of its programs, the ceiling of a run |

cmake and ctest run through `sushicore.cmake_driver.CMakeDriver` with the snapshotted build
environment.

## services/configure_arguments.py

SushiAI configures with the SYCL toolchain `sa toolchain` chooses and against vcpkg. The
libraries it links arrive as packages (see `services/library_packages.py`), so the configure
compiles no source of another repository and provisions nothing. The configure names the toolchain,
because a `clang++` is the compiler of two.

`toolchain_arguments` holds the flags both configures of the repository share: the SYCL-aware
compiler the public headers need, the resource compiler of clang-cl's platform module, and vcpkg's
toolchain file, which puts hwloc where `find_package` sees it. `CMAKE_PREFIX_PATH` and the package
folders are left out, since the consumer also sees the install prefix and resolves its own packages.

## services/build.py

`TreeChoice` of `services/build_trees.py` names the tree of a command: `build/<toolchain>-<type>` and
the words of its flags, `asan` and `tsan` for the two sanitizer sets, so a sanitizer set is fixed by its
tree. A tree that an earlier release configured with the old name, `default-debug` or `distributed-release`, is used on.
The toolchain comes from the settings, so every command works in the tree of the chosen toolchain. `build`, `test`, `run`
and the package check take one `TreeChoice`, whose `built_with` adds what the settings answer, and
`BuildRequest` holds a choice beside the other options of `sa build`.
`--distributed` adds its word to the name, as in `sushisycl-release-distributed`, through sushicore's
`TreeVariants`. `--runs-on any-machine` adds `any-machine` the same way, through sushicore's
`PurposeSwitch` and the CMake variable `SA_ANY_MACHINE`. `build`, `test`, `run`, `train` and
`clean` take `--distributed`; a command without it works in
the plain tree with the layer off, and a plain tree configured with the layer on is refused until
`sa clean` removes it. `K_DEFAULT_TYPE` is sushicore's `K_DEFAULT_BUILD_TYPE`, Debug. Before a
configure, sushicore's `refuse_another_toolchain` stops a tree of another toolchain, which only
`--build-dir` can name, and `refuse_unfit_tree` one configured as another type or feature set, a
`-D` that sets `CMAKE_BUILD_TYPE`, a tree of another generator or source folder, which it answers
with `sa clean`, and a build while the gate's `stop` file exists. A build never removes a tree. The
configure appends the compiler and linker launcher entries of `build_admission.launcher_defines`,
which run every edge through the memory gate, and the compile runs the jobs of `--jobs`, else
of the `build_jobs` key, else of `hardware_threads()`. `--report` marks the ninja log before the compile, then prints and writes what
it gained.

`test` and `run` take the tree from `--type` and `--sanitize`. The commands that forward their
arguments to a program, `train`, `lr-find`, `inspect`, `audit`, `inference`, `import`, `export`,
`prune`, `quantize`, `tokenize` and `demo`, read the plain Debug tree. `train` alone declares options
of its own, `--distributed` and `--runs-on`, and then reads the tree they name.
`clean` removes the build trees its filters select, and only with `--yes`; the rest of `build/`
stays.

## services/testing.py

`cmake/SushiAITestProgram.cmake` registers the cases of each test program in shards, CTest tests
that each run the program with `GTEST_TOTAL_SHARDS` and `GTEST_SHARD_INDEX`, and gives each shard
the CTest label of its size, `small`, `medium` or `large`, from the GTest suite-name prefix, with
the size's timeout per case. The cases of a size named in `SUSHIAI_QUARANTINED_TESTS` run in a
test of their own that carries `quarantined` beside the size. A shard is named
`<program>.<size>_shard_<i>of<N>`; `--filter` is a GoogleTest filter that narrows the cases the
shards run. `sa test --label` takes a `Suite`: one of those labels, `gating`, `all` or `package`.

`K_SUITE_LABELS` maps each suite to the labels the shared test command of sushicore selects.
`gating`, the default, names none, so that command takes `small` and `medium` and leaves the
quarantined out. `all` selects the three sizes and the quarantined.

`package` is neither a CTest label nor part of `all`, and has no row. It is an out-of-tree consumer
of the installed package, which has to be installed and configured on its own before it can run.

`test()` passes `--jobs` to ctest as the number of tests run at once, and leaves the count
to sushicore when it is omitted: the `build_jobs` key, else the hardware threads less four, lowered to fit
the free memory. It refuses `--filter`, `--repeat` and `--jobs` for the package
suite. All three are ctest knobs and that suite runs no ctest, and refusing is better than accepting a flag and silently doing
nothing with it.

`all` means every CTest test, which is not every test the repository has. `test()` prints a
line that says so and names `sa test --label package`.

## services/demo.py

`K_DEMO_TARGETS` maps `sa demo <name>` to the executable that is that demo. A demo is a
separate binary from an example on purpose: it is a supported entry point with a stable flag
and output contract, while `applications/examples/source/example.cpp` is a teaching file people
are meant to edit. [`applications/examples/README.md`](../applications/examples/README.md) has
the full argument.

## services/package_check.py

`find_package(SushiAI)` is what a third party gets. `check_package` installs the tree, configures
`tests/package/` against the install prefix, and builds and runs it. The prefix holds SushiAI alone;
the consumer takes the packages of SushiLog, SushiProfiler, SushiRuntime and SushiBLAS as the build
chose them: by the recorded device targets, the distributed layer and the set of `--sanitize`.

`deploy_libraries` copies the libraries of the prefix, of the package folders and vcpkg's hwloc beside
the consumer's program on Windows: `sushiruntime.dll` imports `hwloc-15.dll`, and CMake's interface
names no library that is linked `PRIVATE`. `consumer_environment` takes the same folders off `PATH`,
so a library missing beside the program ends the run.

### The check starts from nothing

`check_package` removes the install prefix and the consumer build directory before it does
anything else. A stale prefix would let a header deleted since the last run keep satisfying
an include. A stale consumer directory would let a DLL staged by an earlier run, or by hand,
keep satisfying the loader, and that is how a deployment regression hides. This was found
the hard way: a hand-copied `hwloc-15.dll` from a manual run months earlier was still in the
directory, and the run step proved nothing.

### The consumer's configure

The consumer configure passes `--no-warn-unused-cli`. The consumer is CXX-only and never
invokes vcpkg's own installer, so a couple of the shared toolchain flags go unread there and
that is expected. Silencing that one warning keeps a clean run clean, and anything else
cmake has to say still comes through.
