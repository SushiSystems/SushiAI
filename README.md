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

## Performance

An NVIDIA GeForce RTX 3080 Ti, FP32 unless a row says FP16, measured on 2027-01-01. Above 1.00x SushiAI is faster.

| Work | Against | SushiAI | Peer | Ratio |
| --- | --- | ---: | ---: | ---: |
| yolov7-tiny training step, batch 16 at 416 | Darknet with cuDNN | 73.36 ms | 107.00 ms | 1.46x |
| yolo26n, one image at 640 | Ultralytics on PyTorch | 2.91 ms | 6.55 ms | 2.25x |
| yolov8n training step, batch 16 at 640 | Ultralytics on PyTorch | 67.92 ms | 69.75 ms | 1.03x |
| YOLOv4, one image at 608, FP16 | Darknet with cuDNN | 7.93 ms | 11.35 ms | 1.43x |
| YOLOv4, one image at 608 | Darknet with cuDNN | 14.93 ms | 13.06 ms | 0.88x |
| yolov8n, 16 images at 640 | Ultralytics on PyTorch | 22.76 ms | 22.05 ms | 0.97x, equal within the noise |
| yolov8n, 16 images at 640, FP16 | Ultralytics on PyTorch | 15.53 ms | 15.28 ms | 0.98x |

The numbers were taken on the SushiBLAS commits that led to v0.9.0. [`docs/reference/BENCHMARKS.md`](docs/reference/BENCHMARKS.md)
has every case, the method and the known gaps.

## Documentation

[`docs/README.md`](docs/README.md) indexes the manual. The
[tutorial](docs/getting_started/TUTORIAL.md) goes from an empty checkout to a model that trains.
Contributors read [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md).

## Licence

SushiAI is open source under the Apache License 2.0; see [LICENSE](LICENSE). [NOTICE.md](NOTICE.md) lists the third-party components.
