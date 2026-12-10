# Frequently asked questions

Short answers for a developer meeting SushiAI for the first time: what it is, what it needs, how
to build and consume it, how it sits in SushiStack, what it does not do yet, how it is licensed
and where to report a problem. Each answer links to the manual page that holds the detail.

## What is SushiAI?

SushiAI is the AI/ML head of SushiStack: a C++17 library with a graph-native autograd core, a
memory planner, a fusion pass and mixed-precision dtype plumbing. It traces a model once into
its own graph IR, differentiates that IR into more IR, fuses it, plans every buffer's address,
lowers the result to a SushiRuntime `TaskGraph` once, compiles it once and replays it per batch.
A regression test pins `compile_count() == 1` however many batches run.

The tree builds three libraries: `sushiai` (the graph, the layers, the optimizers, the training
loop and the checkpoints), `sushiai_vision` and `sushiai_language`. The
[tutorial](../getting_started/TUTORIAL.md) walks from an empty checkout to a trained model.

## How does SushiAI relate to SushiRuntime, SushiBLAS and the rest of SushiStack?

SushiAI is built on SushiBLAS's tensor and BLAS layer, and SushiBLAS runs on SushiRuntime's task
graph. SushiAI writes no SYCL: no file names a `sycl::` type or submits to a queue, every
compute call goes through SushiBLAS, and the twelve per-domain tables under `modules/core/graph/source/lowering/`
turn IR into those calls, each through a view built from the step's `SushiBLAS::TaskRecorder`.
The library target `SushiAI::sushiai` links `SushiRuntime::core`, `SushiRuntime::api`,
`SushiBLAS::sushiblas` and `SushiLog::SushiLog` `PUBLIC`.

The [glossary](../reference/GLOSSARY.md) defines SushiStack as the set of repositories
SushiRuntime, SushiBLAS, SushiEngine, SushiAI and the hub. `hub` is the workspace CLI that
installs module CLIs and provisions several checkouts. The `sa` CLI is modelled on SushiEngine's
`se` and shares the stack's bundled toolchain. Section 2 of the
[architecture page](../architecture/ARCHITECTURE.md) describes how the two dependencies are
resolved.

## What do I need before I can build SushiAI?

- Git, Python 3.11 or later, and CMake 3.20 or newer (3.22 for the test suite).
- A SYCL 2020 compiler. SushiAI builds with the bundled intel-llvm `clang++`, which `sa setup`
  installs.

`sa setup` also fetches SushiRuntime, SushiBLAS, SushiLog and SushiProfiler at the tags
`cli/sushistack.deps.toml` pins, and provisions the C++ dependencies into the shared root,
`~/.sushisystems` or the directory `SUSHISYSTEMS_HOME` names. `sa doctor` reports whether the
machine can build SushiAI. [Install](../getting_started/INSTALL.md) has the detail.

## How do I install and build SushiAI?

```bash
git clone https://github.com/SushiSystems/SushiAI.git
cd SushiAI
pip install -e ./cli      # puts `sa` and `sushiai` on your PATH
sa setup                  # provisions the toolchain and writes cli/config.local.toml
sa build                  # debug build, the default
sa test                   # small and medium tests
sa run sushiai_core_tests   # one tier's cases in one process
```

`sa` and `sushiai` are the same program. `sa config` prints what the CLI resolved and where each
value came from. `sa build --type release` and `sa build --type relwithdebinfo` select the other
build types, each in a tree of its own, and `-D VAR=VALUE` passes a CMake cache variable through
to the configure step. With SushiHub, [Install](../getting_started/INSTALL.md) gives the route,
and the [CLI guide](CLI_GUIDE.md) covers every command.

## How do I run a first training run?

Run `sa demo mlp` after a build. It trains a two-layer MLP end to end and prints the compile
count, the loss per epoch and the final accuracy. `sa demo mlp --help` prints
the full flag list.

The demo trains on MNIST when the training split's two IDX files are under `data/mnist`, or
under the directory `--mnist-dir` names. Those files are not shipped and not downloaded, so
without them the demo trains on a seeded synthetic classification problem and says so in its
header and its result block. The [tutorial](../getting_started/TUTORIAL.md) explains each line
of the output.

## How do I use SushiAI from my own CMake project?

Install SushiAI to a prefix, then call `find_package` and link the exported target:

```cmake
find_package(SushiAI REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE SushiAI::sushiai)
```

You must supply the same SYCL compiler every library in the chain was built with, a
`CMAKE_PREFIX_PATH` that names the install prefixes of SushiAI and of the Sushi libraries it
links, and their shared libraries on the loader path at run time. The SYCL requirement holds even
for a program that only calls `SushiAI::version_string()`, because linking `SushiAI::sushiai`
puts SushiBLAS's `-fsycl` link option on your target.

`add_subdirectory(path/to/sushiai)` gives the same target; set `SA_BUILD_TESTS=OFF` before it to
keep SushiAI's suite out of your CTest run. `tests/package/` in the repository is a working
consumer. The [integration guide](INTEGRATION.md) holds the detail and a troubleshooting
section.

## Which C++ standard must my project use?

C++17, the standard SushiAI, SushiBLAS and SushiRuntime are built to. `tests/package/` builds its
consumer at C++17, and no test builds a consumer at a later standard.

## Can I describe a model in a file instead of in C++?

Yes. `sushiai train` and `sushiai inference` read JSON:

```bash
sushiai train      applications/examples/heavy_mlp/train.json
sushiai inference  applications/examples/heavy_mlp/model.json \
                   applications/examples/heavy_mlp/heavy_mlp.sushi \
                   applications/examples/heavy_mlp/eval.json
```

`model.json` describes the architecture, `train.json` the objective, data, optimizer, epochs and
checkpoint, and `eval.json` the data to evaluate on. Each document leads with a version key. An
unknown key or `type` is an error that lists what is accepted, and relative paths resolve
against the configuration file's own directory. The
[running models guide](RUNNING_MODELS.md) shows the schemas.

A checkpoint written by a hand-written `Sequential` loads into a `LayerStack` built from the
equivalent `model.json`, and the reverse.

## How does a call report a failure?

A call that allocates, records, compiles or runs returns a `Status` or a `Result<T>`
(`failure/status.hpp`, `failure/result.hpp`). `AdamW`, `SGD`, `Trainer`, `LossScaler`, `StepScalars`
and the datasets are built by a static `make`, `CompiledStep` by `compile`, and the checkpoint
stream classes by `CheckpointWriter::create` and `CheckpointReader::open`; each returns a
`Result`. `initialize`, `save_checkpoint` and `load_checkpoint` return a `Status`.
`seam/seam.hpp` turns an exception of SushiBLAS or SushiRuntime into a status.

Code that touches no device returns a `Status` or a `Result` as well: the graph builder, the
layers' `forward`, `Autograd::differentiate` and `build_layer_stack`. Reading `value()` from a
failed `Result` is a misuse and stops the process.

## Does SushiAI support mixed precision?

Yes. `--precision mixed` runs the matrix products, and the bias and activation a fused GEMM
folds into them, in fp16. The master weights, gradients, reductions and the optimizer update
stay fp32. `--loss-scale S` adds gradient loss scaling: the backward seed is multiplied by `S`,
which must be a power of two, every gradient is screened for infinities and NaNs, and the scale
halves on overflow.

The documents make no speed claim for it. In the run on the [demo page](DEMO.md), on a machine
with no fp16 matrix unit, half arithmetic is emulated and the mixed run took 9364.9 ms against 2105.9 ms for
fp32. Both runs ended at a loss of 0.000380 and 100% accuracy. A GELU layer is not folded into
its GEMM under mixed precision. Section 5.3 of the
[architecture page](../architecture/ARCHITECTURE.md) gives the reasons.

## What does SushiAI not do yet?

`sa backlog list` prints the open work, the log-softmax and `K_NLL_LOSS` fusions and bfloat16
among it. [Known issues](../backlog/README.md) records what behaves wrongly or narrowly today:

- In mixed precision an overflowed gradient skips that parameter's update only; the other
  parameters still step.
- `gradcheck` cannot verify a mixed-precision graph. Check the rule in FLOAT64.
- NVIDIA Pascal GPUs (GTX 1060, compute capability 6.1) fail when the OpenCL loader ingests
  SPIR-V. The workaround is to set `ONEAPI_DEVICE_SELECTOR` to `opencl:cpu`.

## How is SushiAI licensed?

SushiAI is open source under the Apache License 2.0, and [`LICENSE`](../../LICENSE) is the
binding text. Any use is allowed, commercial use included, as long as the licence and the notices
travel with the code.

Third-party components are listed in
[`NOTICE.md`](../../NOTICE.md).

## Where do I report a problem?

For anything that is not sensitive, open a GitHub issue or Discussion.
[Known issues](../backlog/README.md) lists the defects already recorded.

Do not open a public issue for a security problem. Report it privately by email to
mustafagarip@sushisystems.io, through the community Discord, or with GitHub's private
vulnerability reporting under the repository's Security tab. The
[security policy](../../.github/SECURITY.md) promises an acknowledgement within 72 hours and an
initial assessment within 7 days, and asks that a security bug specific to SushiBLAS or
SushiRuntime go to that repository.
