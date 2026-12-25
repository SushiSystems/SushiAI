# Frequently asked questions

Short answers for a developer meeting SushiAI for the first time. Each one links to the page that
holds the detail.

## What is SushiAI?

A C++17 library for training and running neural networks on SYCL devices. It traces a model once
into its own graph, differentiates that graph, compiles it once and replays it for every batch.
The main library is `SushiAI::sushiai`; computer vision and language models have their own,
`SushiAI::vision` and `SushiAI::language`. Start with the
[tutorial](../getting_started/TUTORIAL.md).

## How does SushiAI relate to SushiRuntime and SushiBLAS?

SushiRuntime runs the task graph. SushiBLAS provides the tensor and BLAS operations on top of
it, and SushiAI builds models and training on top of SushiBLAS. SushiAI also logs through
SushiLog and profiles through SushiProfiler; see [profiling a run](PROFILING.md). The
[architecture page](../architecture/ARCHITECTURE.md) shows how the layers fit together.

## What do I need to build it?

Git, Python 3.11 or newer and CMake 3.29 or newer. You don't need to install a SYCL compiler or
the other Sushi libraries first: `sa setup` downloads them. `sa doctor` reports whether your
machine can build SushiAI. See [Install](../getting_started/INSTALL.md).

## How do I get and build it?

```bash
git clone https://github.com/SushiSystems/SushiAI.git
cd SushiAI
pip install -e ./cli
sa setup
sa build
sa test
```

`pip` puts the `sa` command on your path; `sushiai` is the same program. If you use SushiHub,
follow [Install](../getting_started/INSTALL.md). The [CLI guide](CLI_GUIDE.md) covers every
command.

## How do I run a first training run?

After a build, run `sa demo mlp`. It trains a small classifier end to end and prints the loss and
accuracy. It uses MNIST if the training files are under `data/mnist`, and otherwise generates a
synthetic problem and says so. The [demo page](DEMO.md) explains the output.
`sa run sushiai_example` runs a complete training program you can read and edit.

## Can I describe a model in a file instead of in C++?

Yes. A [model file](MODEL_FILE.md) holds the architecture and a training file holds the data,
objective and optimizer, both in JSON. [Running models](RUNNING_MODELS.md) covers training,
evaluation, import and export.

```bash
sushiai train applications/examples/heavy_mlp/train.json
```

Before a long run, you can [inspect it](INSPECTING_A_RUN.md) or
[find a learning rate](FINDING_A_LEARNING_RATE.md).

## Can I train one model on several machines?

Yes, with a distributed build. The training file states which machine computes which rows of a
batch. The master runs `sushiai train` and every other machine runs `sushiai_worker`.
[Training on a cluster](TRAINING_ON_A_CLUSTER.md) gives the steps.

## Does it support mixed precision?

Yes. Pass `--precision mixed` to the demo, or set `precision` in a training file. Compute-heavy
operations then run in half precision, and gradient loss scaling guards against overflow. Whether
it is faster depends on your hardware. [Running models](RUNNING_MODELS.md) gives the
training-file keys.

## How do I use SushiAI in my own CMake project?

Install SushiAI to a prefix, then find and link it:

```cmake
find_package(SushiAI REQUIRED)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE SushiAI::sushiai)
```

Your project needs C++17, the same SYCL compiler SushiAI was built with, and the install prefixes
of SushiAI and its Sushi dependencies on `CMAKE_PREFIX_PATH`. The
[integration guide](INTEGRATION.md) covers `add_subdirectory`, run-time libraries, error handling
and troubleshooting.

## How is SushiAI licensed?

Under the Apache License 2.0; [`LICENSE`](../../LICENSE) is the binding text. Commercial use is
allowed. Third-party components are listed in [`NOTICE.md`](../../NOTICE.md).

## Where do I report a problem?

Open a GitHub issue with your platform, the exact `sa` command and a small way to reproduce it.
Check [known issues](../backlog/README.md) first, and the
[changelog](../reference/CHANGELOG.md) for what has changed.

Do not report a security problem in a public issue. Follow the
[security policy](../../.github/SECURITY.md) to report it privately.
