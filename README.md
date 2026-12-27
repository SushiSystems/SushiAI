# SushiAI

SushiAI is a C++17 library for training and running neural networks on SYCL devices, for
developers who build on [SushiBLAS](https://github.com/SushiSystems/SushiBLAS) and
[SushiRuntime](https://github.com/SushiSystems/SushiRuntime).

A model is traced into SushiAI's own graph, differentiated as a graph, compiled once and
replayed for every batch.
[`applications/examples/source/example.cpp`](applications/examples/source/example.cpp) is a
complete training program; `sa run sushiai_example` runs it after a build.

## Build

Standalone, with Git, Python 3.11 or later and CMake; `sa setup` fetches SushiRuntime, SushiBLAS
and the other Sushi libraries:

```bash
git clone https://github.com/SushiSystems/SushiAI.git
cd SushiAI
pip install -e ./cli             # puts sa and sushiai on PATH
sa setup                         # provisions the toolchain and the C++ dependencies
sa build
sa test                          # small and medium tests
sa demo mlp                      # trains a small classifier end to end
```

With SushiHub: `hub add sushiai` and `hub install-cli sushiai`, or `hub link sushiai <path>` for
a checkout you already have. [`docs/getting_started/INSTALL.md`](docs/getting_started/INSTALL.md)
has the prerequisites for both, and [`docs/guides/CLI_GUIDE.md`](docs/guides/CLI_GUIDE.md) lists
every command.

## Status

An MLP trains end to end, with memory planning, kernel fusion, mixed precision and gradient
loss scaling. A model can also be described as a JSON file and saved to a checkpoint.
`sa backlog list` lists what does not work yet,
and [`docs/design/PROGRAMME/README.md`](docs/design/PROGRAMME/README.md) lists what is planned.

## Documentation

[`docs/README.md`](docs/README.md) indexes the manual. The
[tutorial](docs/getting_started/TUTORIAL.md) goes from an empty checkout to a model that trains.
Contributors read [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

## Licence

SushiAI is open source under the Apache License 2.0; see [LICENSE](LICENSE). Two scripts under `tools/reference/`, which no part of the library uses, are under the AGPL-3.0. [NOTICE.md](NOTICE.md) names them and lists the third-party components.
