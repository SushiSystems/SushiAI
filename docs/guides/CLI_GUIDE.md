# The SushiAI CLI

SushiAI ships with a small command-line tool that drives everything you do
day to day: building the C++ library, running its tests, running the demo and
the example, and generating documentation. It is a thin wrapper around CMake
and CTest that reads your machine-specific toolchain paths from a config file
so you don't have to retype long compiler flags.

## Requirements

- A SYCL 2020 compiler: SushiSYCL, which `sa setup` or SushiStack provisions, unless
  [`sa toolchain`](#sa-toolchain) chooses another.
- CMake 3.29 or newer, and GoogleTest.
- SushiLog, SushiProfiler, SushiRuntime and SushiBLAS, each as a built package, as
  [ARCHITECTURE.md](../architecture/ARCHITECTURE.md#2-the-sibling-dependency-chain-d3)
  describes.
- C++17, the one standard the whole stack builds at;
  [INTEGRATION.md](INTEGRATION.md#3-what-you-inherit-and-what-you-must-supply) says what that
  means for a consumer.

`sa setup` provisions the toolchain and the C++ dependencies.
[`INSTALL.md`](../getting_started/INSTALL.md) gives the standalone route and the SushiHub route.

## Installing the CLI

The CLI is a Python package that lives in the `cli/` folder. Install it once
and it puts two commands on your `PATH`:

- **`sa`**: short name.
- **`sushiai`**: long name.

They are identical; every example below uses `sa`.

```bash
pip install -e ./cli         # or, with SushiHub: hub install-cli sushiai
```

Either way the install is editable. `sushicore`, the package the stack's CLIs share, is a
PyPI dependency declared in `cli/pyproject.toml`, so pip resolves it with the rest. A frozen
copy would stop tracking `git pull`s on this checkout without ever saying so.

```bash
pip uninstall sushiai-cli    # to remove it later
```

### How the CLI finds your compiler and siblings

SushiAI builds with the SYCL toolchain [`sa toolchain`](#sa-toolchain) chooses and against
**built packages** of SushiLog, SushiProfiler,
SushiRuntime and SushiBLAS, which it builds from their checkouts once. The CLI reads all of this from:

- **`cli/config.toml`**: committed, shared defaults.
- **`cli/config.local.toml`**: your machine's absolute paths (gitignored).

Run `sa setup` once: it fetches the libraries no checkout provides, provisions the toolchain and
writes `cli/config.local.toml` for you. With SushiHub, `hub install` does the same for
several checkouts at once. Run `sa config` to see what the CLI resolved.

## Command overview

| Command | What it's for |
|---------|----------------|
| `sa build` / `test` / `run` / `clean` | Build, test, run, and clean the C++ project |
| `sa package` | Install the Release tree built for any machine to a prefix, `build/dist` by default, and archive it |
| `sa toolchain` | Show the SYCL toolchains, or choose one |
| `sa devices` | Show what each GPU and the processor are used for, or change it |
| `sa docs` | Build the Doxygen API reference into `build/docs/api-site/html/` |
| `sa docs bundle` | Pack the published manual pages and the API reference into one archive |
| `sa demo mlp` | Train an MLP end to end and report the compile count |
| `sushiai train` | Train a model described by a JSON configuration |
| `sushiai lr-find` | Sweep the learning rate of a training file and suggest one |
| `sushiai inspect` | List a model's state, or dry-run a training file on the host |
| `sushiai inference` | Evaluate a trained checkpoint over a dataset |
| `sushiai import` | Write a model of another framework as a model, a weight and a training file; `import weights` writes the `.sushi` file of a model file from a PyTorch or safetensors weight file |
| `sushiai export` | Write a model file, its weights and its training file as the files of ONNX, Caffe or Darknet; `export weights` writes a `.sushi` file as a safetensors or PyTorch weight file |
| `sa audit` | Check the data blocks of a training file before a run |
| `sa prune` | Drop the lowest ranked channels of a model and write the smaller one |
| `sushiai quantize` | Fit the integer grids of float weights from data, without training them |
| `sushiai tokenize` | Learn a byte-pair vocabulary from a corpus, or encode a corpus with one |
| `sa profile` | Read a profiling record with SushiProfiler's `sp`; `sa train --profile` and `sa inference --profile` write one |
| `sa config` | Show the resolved configuration |
| `sa env` | Show the environment your builds run under |
| `sa setup` | Provision the dependencies and write the tool paths |
| `sa doctor` | Report whether this machine can build SushiAI |
| `sa link` / `unlink` | Add this checkout to a workspace's module registry, or remove it |
| `sa backlog` / `design` / `map` | Read and change the project's records |

Run any command with `--help` to see its options.

`sa --version` prints `sushiai-cli` and its version. `sa --describe` prints the
command catalogue as JSON: every command, its options and their defaults.

A failure you can act on, such as a `cli/config.toml` that is not valid TOML,
ends in one line naming the file and exit code 1. Ctrl+C while a build, a test
run or a launched program is running stops it and exits 130.

## `sa build`

```bash
sa build                  # Debug build (the default), in build/<toolchain>-debug
sa build --type release   # Release build, in build/<toolchain>-release
sa build --type relwithdebinfo
sa build --report         # print the time and memory per kind of edge after the build
sa build --jobs 4         # compile with four jobs; left out, the build_jobs key, else the hardware threads
sa build --keep-going     # after an error, go on with every step that does not need it
sa build --distributed    # also build the distributed layer and sushiai_worker, in build/<toolchain>-debug-distributed
sa build --lean           # a consumer package: the libraries, sushiai_import, what they load
sa build --build-dir build/pkg-x   # build in this tree instead of build/<toolchain>-<type>
sa build --sanitize address-undefined   # ASan and UBSan on host code, in build/<toolchain>-debug-asan; thread for TSan
```

The `--type` (`-t`) option accepts `release`, `debug`, or `relwithdebinfo`. Each type has a tree
of its own, `build/<toolchain>-<type>`, with `asan` or `tsan` behind it for a sanitizer set, such as
`build/sushisycl-debug-asan`. A tree that an earlier release configured
with the old name, `default-debug` or `distributed-release`, is used on. A configure
never gives an existing tree another type, so switching types never recompiles a tree; a tree
configured as another type, or a `-D CMAKE_BUILD_TYPE=...`, stops the build with a message.
`sa test` and `sa run` take `--type` and `--sanitize` too and read the tree they name. `sa train`,
`sa lr-find`, `sa inspect`, `sa audit`, `sa inference`, `sa import`, `sa export`, `sa prune`,
`sa quantize`, `sa tokenize` and `sa demo` read the default Debug tree; `sa train --distributed`
reads the distributed one.

### What a build is made for

`sa build` compiles kernels for the devices of this machine, which is the fastest build to make.
`sa build --runs-on any-machine` compiles them for every GPU the SYCL toolchain can reach and for each card
SushiBLAS is tuned for, in a tree of its own, `build/<toolchain>-<type>-any-machine`, and takes SushiRuntime and SushiBLAS
as packages built the same way. It compiles each kernel once per GPU generation, so it takes
longer. Only `sa package` needs it, and that command packs `build/<toolchain>-release-any-machine` unless told otherwise:

```bash
sa setup --runs-on any-machine   # once: what NVIDIA and AMD cards need, whatever cards are here
sa build --type release --runs-on any-machine
sa package
```

`sa setup`, `sa build`, `sa test`, `sa run`, `sa train` and `sa package` take `--runs-on this-machine | any-machine`. `SUSHI_RUNS_ON` in
the environment and `runs_on` in `cli/config.local.toml` set it for every command, and the option wins over both.
The rounding and the optimisation of the kernels are the same in both, so a test on this machine checks the
arithmetic you give away. `SA_NATIVE_ARCH=ON` compiles for the processor of this machine and is refused in a tree
for any machine.

Every configure runs the compiles and links through the memory gate of sushicore, which admits
an edge only when its measured peak fits in the free memory. The gate keeps its state in
`build/build_gate/`; a file named `stop` there makes the build refuse. `--report` prints the
measurements and writes `build_report.json` into the tree.

`--distributed` sets `SA_ENABLE_DISTRIBUTED=ON` for SushiAI and forwards it to SushiRuntime and
SushiBLAS, which builds `modules/core/distribution` and `sushiai_worker` in a tree of its own,
`build/<toolchain>-<type>-distributed`. Without it, or with `--no-distributed`, `sa build` works in the plain
tree, where the layer is off.

`sa build` links SushiLog, SushiProfiler, SushiRuntime and SushiBLAS as built packages. It
builds a missing one once through the library's own CLI, reuses it afterwards, prints one
`reused` or `built` line per library, and hands CMake each package's config folder as
`-D<Package>_DIR`. With `--distributed`, the SushiRuntime and SushiBLAS packages are built with
their distributed layers. If a checkout is missing, `sa build` stops with a message that names
it. `sushiruntime_dir` / `sushiblas_dir` in `cli/config.local.toml` (or `SUSHIRUNTIME_DIR` /
`SUSHIBLAS_DIR` in the environment) point a package build at another checkout; they are not
passed to CMake. The folders of the packages are written to `.sushiai_package_dirs.json` in the tree,
and `sa test`, `sa run`, `sa train`, `sa inference` and the demos put them first on the library
search path.

### `-D` / `--define`: CMake cache variables

```bash
sa build -D SA_BUILD_TESTS=OFF
sa build -D SA_BUILD_TESTS=OFF -D SA_ENABLE_PROFILER=OFF
sa build --sycl-targets "spir64;nvidia_gpu_sm_61" -D SA_BUILD_TESTS=OFF
```

Repeatable, `VAR=VALUE`, passed straight through to `cmake`: the same flag
`sb build` takes. A malformed entry exits 2 before the build tree is touched,
with the message naming what you typed.

Two things worth knowing:

- **The values are cached.** They persist in the build tree, so dropping the
  flag on a later run does *not* unset them. Pass `VAR=` to clear one, or
  `sa clean --yes` to start over.
- **They are appended last**, after every default the CLI sets, so an explicit
  `-D` is never silently outranked by one of them.

AOT device targeting is the `--sycl-targets` option. It passes `-D SB_SYCL_TARGETS=<list>` to
`sb build` of the SushiBLAS package, so another list is another package and an equal one is
reused. The device units of this tree compile for the devices of the package. Left out, the list of
the last build stays; an empty string clears it. Any other variable of SushiBLAS or SushiRuntime is not a cache variable
of this build tree: those libraries are built as packages by their own CLIs.

## `sa test`

```bash
sa test                          # small and medium, without the quarantined: the default
sa test --label small
sa test --label medium
sa test --label large            # a real GPU or a long run
sa test --label quarantined      # the intermittent tests, each with a backlog entry
sa test --label all              # every CTest test
sa test --label package          # the out-of-tree package consumer (no CTest)
sa test --type release           # the tests of the Release tree
sa test --cli                    # the CLI's own pytest tests, small and medium
```

```bash
sa test --filter 'Small_Version.*'  # GoogleTest filter over 'Suite.Case' names
sa test --repeat 5            # re-run each test up to 5x, stop on first failure
sa test --jobs 3              # run at most 3 tests at once
```

The three sizes come from the GTest suite-name prefix (`Small_*`, `Medium_*`,
`Large_*`) and nothing else; `cmake/SushiAITestProgram.cmake` gives each its label and
its timeout of 1, 10 or 120 seconds per case, and a suite without a prefix fails the configure.
Without a GPU the first `sa test` also compiles the kernels for the processor, an estimated 15
minutes on four cores of a Ryzen 7600X; the build tree keeps them for the next run.

For GoogleTest-level options CTest doesn't expose, run the binary directly
with `sa run` and pass flags after `--`.

`sa test` needs a build with `SA_BUILD_TESTS=ON`, which is the default; a tree
configured with `-D SA_BUILD_TESTS=OFF` has no SushiAI tests registered.

### `--label package`

Every other suite is a CTest label. This one is not, and runs no CTest at all.
It installs SushiAI to `package/prefix` of the tree, configures `tests/package/`
into `package/consumer` of the tree against that prefix, builds it and runs it:
the way a third party consumes the library, through `find_package(SushiAI)`,
with no access to this source tree. Both intermediates live under the tree,
so `sa clean` reclaims them.

This is the only test in the repo that can see what `find_package(SushiAI)`
actually hands somebody. Every in-tree test includes individual headers from
the source tree, so a public header that the umbrella names but
`install(DIRECTORY)` does not ship, or that only compiles because a sibling
checkout happened to sit next to it, is invisible to all of them.

**What it does not cover**, and this is worth being exact about since the
suite was written in response to a header bug: the suite compiles what
`SushiAI/SushiAI.hpp` names, so it catches *referenced but not installed*. The
inverse: *installed but never referenced by the umbrella*, which is the actual
bug that prompted this work, four headers missing from the umbrella: it cannot
catch by construction. A header the umbrella does not name is simply never
compiled, and nothing fails. That half is checked at configure time instead, in
`sushiai_check_umbrella` in `cmake/SushiAIModule.cmake`: every public header must appear in
the umbrella or the configure fails with the list. The two checks are
complementary and neither subsumes the other.

It also checks what the exported CMake interface *does not* carry: warnings,
`-Werror`, sanitizers, `-march=`, the in-tree policy targets, and the config
layer's private `nlohmann_json`. Those assertions are in
`tests/package/CMakeLists.txt`, because what a consumer inherits is only
observable from the consumer side.

Three things the CLI does on the consumer's behalf, all host-environment
rather than package concerns:

- The install prefix holds SushiAI alone. SushiLog, SushiProfiler, SushiRuntime and
  SushiBLAS are packages of their own (see `cmake/BLAS.cmake`), so the CLI resolves them
  again, hands the consumer configure their `-D<Package>_DIR` folders, and stages their
  libraries from the packages' run-time folders for the `find_dependency` calls in
  `SushiAIConfig.cmake`.
- The consumer configure reuses the same compiler and host-tool flags as the
  main configure, from one shared helper (`toolchain_arguments`), so the two
  cannot drift. `CMAKE_PREFIX_PATH` is the deliberate exception: the consumer
  must also see the install prefix. The package folders are
  excluded from it too: each configure takes them from its own resolved packages.
- On Windows the built binary needs `sushiruntime.dll` **and `hwloc-15.dll`**
  beside it or it exits `0xC0000135` before reaching `main`, which looks like a
  package failure and is not one. hwloc is linked PRIVATE by SushiRuntime and
  so never appears on a consumer's link line, but PRIVATE is a link-time
  statement and the loader does not read `INTERFACE_LINK_LIBRARIES`; hwloc is
  in `sushiruntime.dll`'s import table either way. In-tree binaries get it from
  PATH (`sa` puts the vcpkg installed `bin` there, see `cli/sushiai/env.py`);
  the CLI stages both DLLs for the consumer instead, and runs it with that PATH
  entry and the package folders removed so the staging is actually load-bearing rather than shadowed by
  the developer's environment.

Both `package/prefix` and `package/consumer` of the tree are deleted before
each run: a stale prefix would let a header deleted from the tree keep
satisfying an include, and a stale consumer directory would let a DLL staged by
an earlier run keep satisfying the loader.

It is **not** part of `--label all`, which covers only the CTest tests. A full
install plus a second configure and build costs minutes and is rarely what you
want mid-loop, so `all` prints a line saying the package suite is not included
rather than leaving the gap to be discovered. `--filter`, `--repeat` and
`--jobs` are CTest knobs; passing any of them with `--label package` exits 2 instead of being
silently ignored.

The consumer compiles at C++17, the standard the library is built at.

## The memory ceiling of `sa test` and `sa run`

Both commands cap the memory that the programs they start may commit. The ceiling is
`--memory-limit GB`, else the variable `SA_MEMORY_LIMIT_GB`, else half of the machine's
physical memory, and `--memory-limit 0` applies none. The command prints the ceiling in
force. A test that reaches it fails with `out_of_memory` and the size it asked for. The
ceiling is enforced on Windows only.

```
sa run sushiai_vision_tests --memory-limit 6 -- --gtest_filter=Integration_Darknet*
```

## `sa run`

Runs a built executable. With no target it runs the configured default
(`sushiai_example`).

```bash
sa run                                # run the default target
sa run sushiai_example
sa run --type release sushiai_example # run from the Release tree
sa run --pick                         # pick one of the built examples
sa run --pick --all                   # pick from every program, tests and benchmarks included

sa run sushiai_core_tests -- --gtest_filter='Small_Version.*'
```

`--pick` prints the examples the build registered under `applications/examples/`, each with the
`@brief` of its source. `--all` lists every executable of the tree instead.

## `sa demo`: the AI-7 showcase

```bash
sa demo mlp                              # the defaults
sa demo mlp --epochs 4 --optimizer sgd   # anything you like
sa demo mlp --fusion off                 # the unfused graph, for an A/B
sa demo mlp --no-fuse gemm+bias+relu     # one catalog entry off; repeatable
sa demo mlp --replay off                 # every task submitted at every step, for an A/B
sa demo mlp --activation gelu            # the epilogue that spills its input
sa demo mlp --precision mixed            # fp16 products, fp32 master weights
sa demo mlp --loss-scale 65536           # gradient loss scaling, halving on overflow
sa demo mlp --help                       # the full flag list
```

`--fusion` and `--no-fuse` are how the operator fusion pass is measured rather
than assumed: both spellings produce the same numbers and differ only in how
many kernels they launch, so the comparison has to come from one binary against
one SushiBLAS build. `--no-fuse` takes a form's name exactly as the demo's
`Fusion` line prints it.

`--activation` picks the hidden layer's nonlinearity, and the two it offers are
the two *kinds* rather than a sample of the library's activations. `relu`, the
default, has a gradient that reads its own output, so folding it into the GEMM
epilogue destroys nothing and needs nothing extra. `gelu` has a gradient that
reads its **input**, so `gemm+bias+gelu` only exists because its epilogue
spills that input to a second buffer on the way past (cuBLASLt calls the shape
`GELU_AUX_BIAS`). Measured here on the default schedule, at `--precision fp32`:

| run | `ops per step` | buffers | final loss |
|---|---|---|---|
| `--activation gelu` | 23 | 93.2 KiB | 0.000748 |
| `--activation gelu --no-fuse gemm+bias+gelu` | 25 | 93.2 KiB | 0.000748 |
| `--activation gelu --fusion off` | 31 | 93.2 KiB | 0.000748 |

Two launches saved against the fallback and eight against the unfused graph, at
**no cost in memory at all**: the spill is not a new buffer, it is the
pre-activation the unfused `BIAS_ADD` would have written anyway, kept instead of
eliminated. The identical final loss across all three is the point of the
exercise: the spill is what makes the gradients agree, and
the GELU row of `Medium_FusionTraining.TrainsIdenticallyFusedAndUnfused` pins it as a
byte-for-byte parameter comparison rather than as six printed decimals.

Under `--precision mixed` the GELU layer is **not** folded: the fusion line
shows `gemm+bias` twice, because the tanh approximation computes `x*x*x`,
which overflows fp16 at |x| ≈ 40.3. See
[ARCHITECTURE.md §5.3](../architecture/FUSION_AND_PRECISION.md#53-mixed-precision-is-structure-in-the-ir-not-a-runtime-switch) for why that is a structural
consequence of the pass order rather than a special case.

`--precision` is the same idea for mixed precision. `fp32`, the default,
means every operation computes in the graph's own element type and the cast
pass inserts nothing, so nothing about an existing run changes. `mixed` runs
the matrix products and the epilogues a fused GEMM folds into them in fp16,
keeping fp32 master weights, fp32 gradients, fp32 reductions and an fp32
optimizer update; the demo's `Precision` line reports how many conversions
that cost and in which direction.

**On this machine `--precision mixed` is a correctness switch, not a speed
one.** There is no fp16 matrix unit here, so half arithmetic is emulated and
the mixed run is several times slower: see
[DEMO.md § Mixed precision](DEMO.md#mixed-precision-what---precision-mixed-does-and-what-it-is-worth-here)
for the measured figures. What the flag is for is running the two arms from
one binary and comparing the *loss curves*.

`--loss-scale S` turns on gradient loss scaling: the backward seed is
multiplied by `S`, every gradient is screened for infinities and NaNs, an
overflowed parameter's update is skipped, the scale halves, and 2000 clean
steps double it. `S` must be a power of two so that the unscale before the
update is exact: the demo run at `--precision fp32 --loss-scale 65536`
reports a loss identical to the unscaled one, which is that exactness being
visible rather than a coincidence.

**It makes this demo no better, and that is the honest reading.** fp16 here
neither stalls nor underflows, so the flag is for watching the machinery:
`--precision mixed --loss-scale 65536` overflows once and backs off to 32768
(PyTorch's default scale is too high for this model's fp16 backward pass), and
`--loss-scale 16777216` overflows on every step and walks the scale down eight
halvings, with `compiles: 1` throughout, which is what the scale being a
device-resident value rather than a graph attribute buys.

`sa demo mlp` runs `sushiai_demo_mlp` (`applications/examples/source/demo_mlp.cpp`) from the repo
root, so a relative data path such as the demo's `data/mnist` default means
the same thing wherever you invoked `sa` from. It trains an MLP end to end and
reports the compile count, the per-epoch loss trajectory and the final accuracy. See
[DEMO.md](DEMO.md) for real output.

Two deliberate choices:

- **The demo is its own binary, not `sushiai_example` with flags.** A demo is
  a supported entry point whose flags and printed lines are a contract the
  test suite pins; an example is a teaching file people are meant to edit.
  `applications/examples/source/demo_mlp.cpp`'s header comment argues it in full.
- **Every flag is forwarded verbatim, including `--help`.** The demo owns its
  flag surface; restating it in Typer would give two places to change and one
  to forget. `sa demo --help` still lists the available demos. Until the demo
  is built there is nothing to forward to, so `sa demo mlp --help` prints `sa`'s
  own page and then says to run `sa build`. `sa train` and `sa inference` do
  the same, and `sa profile` does it while `sp` is not on the path.

## `sushiai train`, `inference`, `import`, `export` and `tokenize`

[`RUNNING_MODELS.md`](RUNNING_MODELS.md) describes the commands that train, run, import, export and tokenize from files.
[`FINDING_A_LEARNING_RATE.md`](FINDING_A_LEARNING_RATE.md) describes `sushiai lr-find`, and
[`INSPECTING_A_RUN.md`](INSPECTING_A_RUN.md) describes `sushiai inspect`, and
[`AUDITING_A_DATASET.md`](AUDITING_A_DATASET.md) describes `sushiai audit`.

## `sa toolchain`

```bash
sa toolchain              # list the SYCL toolchains and show the active one
sa toolchain intel-llvm   # build with DPC++ in place of SushiSYCL, the default
```

The choice is written to `cli/config.local.toml`; `SA_SYCL_TOOLCHAIN` makes it for one shell. `sa build`
builds the SushiRuntime and SushiBLAS packages on the same toolchain. The toolchain
is part of the tree's name, as in `build/sushisycl-debug`, so a switch empties no tree, and every
command that reads a tree follows the choice. [sushicore's page](https://github.com/SushiSystems/SushiCore/blob/main/docs/architecture/SYCL_TOOLCHAINS.md)
says what each toolchain needs and which setting names its files.

## `sa devices`

```bash
sa devices                   # list the GPUs and the processor with the level of each
sa devices 3080 main         # make this card the main device
sa devices integrated share  # add the GPU inside the processor
sa devices 9060 off          # leave a card out
sa devices --choose          # set every device in one view
```

The levels are `off`, `build`, `use` and `share`, and each includes the one before it. `sa setup`
installs what the toolchain needs for every maker with a GPU at `build` or above, and a build compiles
kernels for those GPUs alone. A GPU at one of those levels whose toolkit is missing is named in a
warning. On `sushisycl` an NVIDIA card needs `ptxas`, libdevice and `cuda.h` in place of the CUDA
toolkit, and an AMD card no HIP adapter. The choice is kept in `devices.txt` under `~/.sushisystems`
and holds for every Sushi program of this machine. `SUSHI_DEVICES` makes it for one process: with
`SUSHI_DEVICES=cpu`, which a CI job sets, `sa setup` installs no GPU toolkit. [sushicore's page](https://github.com/SushiSystems/SushiCore/blob/main/source/sushicore/devices/README.md)
describes the levels, the names and the rule that holds without a choice.

Setup and the build read the levels. A running program does not: it uses every device it holds
kernels for, so `main`, `use` and `share` are kept and change nothing there yet.

## `sa clean` and `sa docs`

```bash
sa clean                                       # say which trees it would remove, remove none
sa clean --yes                                 # remove every build tree
sa clean --type debug --yes                    # remove the plain Debug tree only
sa clean --sanitize address-undefined --yes    # remove the ASan trees
sa clean --toolchain sushisycl --yes           # remove the trees of one toolchain
sa docs        # build the Doxygen API reference
sa docs bundle --release 1.2.3   # pack the documentation bundle
```

`sa clean` removes build trees and nothing else under `build/`: the generated API
reference and the downloaded models stay. A tree that a program holds a file in
open is named in one error line, with exit code 1.

`sa docs` was `sa doxygen`. The old word still runs, prints one notice naming
the new one when it runs on a terminal, and is removed after 2027-03-25; `SA_NO_DEPRECATION_NOTICE=1`
silences the notice. `sa run --sort` is the same kind of alias of `sa run --pick`.

It runs Doxygen against `.config/doxygen/Doxyfile`.

Output lands in `build/docs/api-site/html/`, and warnings (every public symbol
missing a doc comment) in `build/docs/api-site/doxygen-warnings.log`. Both are
gitignored; the log is where the documentation debt is read off, and
`WARN_AS_ERROR` is deliberately `NO` so a missing `@param` cannot fail a docs
build.

Scope is the headers and READMEs under `modules/` and the API reference page, without the
`Detail` namespaces.

Doxygen itself is an external tool, not vendored: install it or point
`doxygen_exe` in `cli/config.local.toml` at an existing binary; the command
prints the right install line if it cannot find one. `sa setup` installs one
with the rest of the shared tools.

`sa docs bundle --release X.Y.Z` writes `docs-bundle-X.Y.Z.tar.gz` and its
`.sha256` file to `build/docs/bundle/`; `--out` names another folder. The
archive is what `docs.sushisystems.io` reads. `docs/publish.toml` lists the
sections of `docs/` that go into it and the pages that stay out. Because that
file sets `api = true`, the command runs the same Doxygen build as `sa docs`
and adds the XML from `build/docs/api-site/xml/`. It stops, naming the page
and the line, when a published page has no level-one heading, has no link from
`docs/README.md`, or links to a file that does not exist. Without `--release`
it exits 2. The release is three integers: `v1.2.3` and `1.2.3-rc1` are
refused.

## `sa config` and `sa env`: diagnostics

```bash
sa config         # print the resolved config and where each value came from
sa env            # print the environment the cmake, ctest and run subprocesses run under
sa env --all      # show every variable, not just the build-relevant ones (-a for short)
```

`sa config` prints the configured package checkouts, the compiler, and the
vcpkg root, plus the source of each field: `default`, `config.toml` or
`env:<VARIABLE>`. A value from `cli/config.local.toml` is reported as
`config.toml`, and a value from the workspace file as `default`.

## `sa setup`

```bash
sa setup --dry-run   # report what is missing and what would be written
sa setup             # provision it
```

Provisions what `cli/sushistack.deps.toml` lists, and what the fragments of
SushiRuntime and SushiBLAS list, into the shared root, `~/.sushisystems` (or
`SUSHISYSTEMS_HOME`). It then writes the tool paths it found to
`cli/config.local.toml` and prints the doctor report. Before that it fetches each pinned Sushi
library that no directory or sibling checkout provides. Of the SYCL toolchains it installs the one
`sa toolchain` chose. That is SushiSYCL by default, with the `clang++` it compiles through and, for
an NVIDIA GPU, NVIDIA's `ptxas`, libdevice and `cuda.h`.

- `--dry-run` reports what is missing and what would be written, and changes nothing.
- `--yes` skips the confirmation prompt before the LLVM download AdaptiveCpp needs on Windows.
- `--accept-licences` accepts the licences it would ask for, such as NVIDIA's, for a run nobody watches.
- `--toolchain <name>` also installs that toolchain. Repeatable.

`sa setup` covers this checkout and the libraries it builds on; with SushiHub, `hub install`
provisions several checkouts at once.

## `sa doctor`

Reports whether this machine can build SushiAI, one row per check, and exits
non-zero when a required check fails.

- `--for GROUP` runs only that group's checks and counts its optional checks as required.

## `sa link` and `sa unlink`

`sa link` records this checkout in a SushiStack workspace's module registry;
`sa unlink` removes it.

- `--workspace <path>` names the workspace root.

## Building without the CLI

The CLI builds a package of each library SushiAI needs and hands each to CMake as
`SushiRuntime_DIR`, `SushiBLAS_DIR`, `SushiLog_DIR` and `SushiProfiler_DIR`. A configure without
the CLI has to supply the same four.
