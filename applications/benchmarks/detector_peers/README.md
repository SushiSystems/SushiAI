# detector_peers

**Describes:** `applications/benchmarks/detector_peers/`

Times SushiAI beside Ultralytics and Darknet on the same weights and images. Each side runs in a process of its own, in
turn. [`docs/reference/BENCHMARKS.md`](../../../docs/reference/BENCHMARKS.md) holds the numbers and the method. The program
runs on Windows, since it names Darknet's Windows executables.

## What it needs

- SushiAI, built with `sa build --type release`.
- A Python environment with `torch` for CUDA, `ultralytics` and `opencv-python`. The numbers used 2.14.1+cu126 and 8.4.174.
- The images of COCO128, with their `labels/` folder beside `images/`.
- A models folder with `ultralytics/<model>.pt`, `darknet/<model>.cfg`, `darknet/<model>.weights` and
  the class names of COCO as `coco.names` in `darknet`.
- A Darknet folder with the sources of `https://github.com/AlexeyAB/darknet` in `src/` and its build in `build_cuda/`.

Build Darknet with cuDNN, since without it Darknet is slower. Its CMake file turns FP16 inference on for the
architecture `86` and leaves it off for `86-real`, so two builds give the two executables:

```bat
cmake -S src -B build_cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=ON -DENABLE_CUDNN=ON ^
  -DENABLE_OPENCV=OFF -DENABLE_VCPKG_INTEGRATION=OFF -DCMAKE_CUDA_ARCHITECTURES=86 ^
  -DCUDNN_INCLUDE_DIR=<cudnn>/include -DCUDNN_LIBRARY=<cudnn>/lib/cudnn.lib
cmake --build build_cuda --target darknet
```

Copy `darknet.exe` to `darknet_half.exe`, configure again with `86-real`, build, and copy it to `darknet_fp32.exe`. The
cuDNN libraries are read from the Python environment's `torch/lib`.

## Running it

```bash
python applications/benchmarks/detector_peers/run_peers.py --models <models> \
  --images <coco128>/images/train2017 --torch-python <environment>/python.exe \
  --darknet <darknet> --output applications/benchmarks/detector_peers/results
python applications/benchmarks/detector_peers/summarise_peers.py applications/benchmarks/detector_peers/results
```

Five rounds take about half an hour. `--rounds` changes their number, and `--only yolov8n` runs the cases whose name holds
that text. The imported models and the run files go to `build/peers/`, about 1.1 GB.

| File | Holds |
| --- | --- |
| `run_peers.py` | The rounds, the accuracy check and the CSV files |
| `peer_cases.py` | The cases: model, work, batch, input and the variants of each side |
| `measurement.py` | The samples of one process, the sample counts and the call of a program |
| `sushiai_side.py`, `ultralytics_side.py`, `darknet_side.py` | How each side is run and read |
| `ultralytics_process.py`, `ultralytics_accuracy.py` | What runs inside the Ultralytics environment |
| `summarise_peers.py` | The ratios, their intervals and the tables |

## Results format

`results/` holds the output of the published session, unedited. Each file carries a `format_version`: 1 in `timings.csv`,
2 in `accuracy.csv`, whose version 1 had no `variant` column and measured FP32 alone. `timings.csv` has one
row per process: the median and quartiles of its samples in milliseconds, the median of the device part where the side can
tell it, a check value (mAP over the timed images, an output value, the last loss or the boxes printed) and the clock after
the run. A side that fails leaves its times empty and gives the reason in `error`.
