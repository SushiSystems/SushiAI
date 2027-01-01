# Benchmarks

**Describes:** `applications/benchmarks/detector_peers/`

SushiAI beside Ultralytics on PyTorch, and beside Darknet, on one NVIDIA GeForce RTX 3080 Ti. Both sides run the same
weights on the same images of COCO128. Lower times are better, and a ratio above 1.00x means SushiAI is faster.

## Summary

| Work | Against | Result |
| --- | --- | --- |
| One image at 640 | Ultralytics as it runs by default | SushiAI ahead on all three models: 1.74x to 2.25x in FP32, 2.85x to 3.06x in FP16 |
| One image at 640, FP32 | Ultralytics exported to TorchScript | SushiAI ahead, 1.17x to 1.43x |
| 16 images at 640 | Ultralytics | FP32: equal on yolov8n and yolo11n, behind on yolo26n (0.96x). FP16: behind on all three, 0.98x, 0.91x and 0.86x |
| 16 images at 640, FP32 | Ultralytics exported to TorchScript | Equal on yolo11n, behind on yolov8n (0.95x) and yolo26n (0.93x) |
| Training, batch 16 at 640, FP32 | Ultralytics | SushiAI ahead: yolov8n 1.03x, yolo11n 1.06x |
| One image at 416 | Darknet with cuDNN | FP32: equal on yolov3-tiny, ahead on yolov4-tiny (1.10x) and yolov7-tiny (1.88x). FP16: ahead on all three, 1.44x to 2.82x |
| Training, batch 16 at 416, FP32 | Darknet with cuDNN | SushiAI ahead: yolov4-tiny 1.25x, yolov7-tiny 1.46x |
| YOLOv4 at 608 | Darknet with cuDNN | One image: behind in FP32 (0.88x), ahead in FP16 (1.43x). Training in FP32: behind, 0.98x |

## Reproduce

[`applications/benchmarks/detector_peers/README.md`](../../applications/benchmarks/detector_peers/README.md) says how to
set up both peers and gives the command. Every number here comes from
[`timings.csv`](../../applications/benchmarks/detector_peers/results/timings.csv),
[`accuracy.csv`](../../applications/benchmarks/detector_peers/results/accuracy.csv) and
[`environment.json`](../../applications/benchmarks/detector_peers/results/environment.json).

## Test bed

| Part | Value |
| --- | --- |
| Date | 2027-01-01, one session |
| Host | AMD Ryzen 5 7600X, Windows 10 IoT Enterprise LTSC 2021 (build 19044) |
| Device | NVIDIA GeForce RTX 3080 Ti, driver 621.47 |
| SushiAI | Commit 9a6e6308 on SushiBLAS 4f2e8f17 and SushiRuntime d90eb166, release build, intel-llvm |
| Ultralytics | 8.4.174 on PyTorch 2.14.1+cu126 and cuDNN 9.10.2 |
| Darknet | AlexeyAB's repository at 59596d7, CUDA 12.6 for `sm_86`, cuDNN 9.10.2, MSVC 14.44, release build |

SushiBLAS v0.9.0 holds 4f2e8f17, and SushiAI pins that release. The numbers were not taken again on it.

## Method

Each side of each case ran in five processes, taken in turn. A process takes 3 warm-up samples and 15 timed ones, and gives
their median. A cell is the median of the five, and the interval comes from resampling the five runs of both sides. An
interval that holds 1.00 is reported as equal.

- **Inference** starts with the batch in host memory and ends with the output in host memory. Suppression and reading the
  image are outside the clock on every side.
- **Training** is one step: copy of the batch, forward pass, loss, gradients and update. Reading and augmenting the images
  are outside the clock.

The sides differ in these ways:

- SushiAI and Ultralytics decode the boxes on the device, inside the clock. SushiAI copies back each anchor's box,
  its best class and that class's score, and for yolo26n the boxes and the class scores of the best 300 anchors.
  Ultralytics copies back each anchor's box and all 80 scores.
- Darknet's clock stops before its boxes are decoded, on the host. SushiAI's time beside Darknet holds the decode, so it
  counts more work.
- SushiAI's FP16 inference keeps the first layer and the outputs in FP32. Ultralytics returns its output in FP16, half the
  bytes of a value.
- A peer's FP16 rows stand beside SushiAI's FP16 time, and its FP32 rows beside the FP32 time.
- SushiAI runs under its profiler, whose record holds the times. The peers are timed by a clock of their own.
- Darknet prints training times in steps of 1 ms, and its loader augments the images, so its loss is not comparable.
- The Darknet build holds a local patch that writes tensors to files when an environment variable asks; none was set.
- `torch.compile` could not run: it needs Triton, which this Windows environment does not have. TensorRT was not tried.

The driver lowers the card from 1665 MHz to 780 MHz or less after some seconds of load. Each row of `timings.csv` holds the
clock right after its run. Every run of the rows marked † ended at the lower clock, and the summary leaves those rows out.
Six runs of other rows ended there too. Three are Darknet's training of YOLOv4: they took 198 to 199 ms, the two at the
full clock 191 and 193. Against those two SushiAI is at 0.95x, so the 0.98x of that row flatters it. The other three are
one run each of yolov8n at one image on Ultralytics in FP32 and in FP16, and of yolo11n training on SushiAI in FP16.

All 340 runs gave a reading.

### Same work on both sides

Every training step reads the same 16 images. After 18 steps in FP32 the loss is 43.70 on SushiAI and 44.58 on Ultralytics
for yolov8n, and 40.49 and 42.11 for yolo11n.

Each project's own code gives this mAP at IoU 0.5 over the 128 images. Their suppression and score limits differ, and what
each of them adds to the gap was not measured:

| Model | Input | SushiAI FP32 | SushiAI FP16 | Peer, FP32 |
| --- | ---: | ---: | ---: | --- |
| yolov8n | 640 | 0.5877 | 0.5882 | 0.6043 Ultralytics |
| yolo11n | 640 | 0.6680 | 0.6675 | 0.6742 Ultralytics |
| yolo26n | 640 | 0.6363 | 0.6403 | 0.6431 Ultralytics |
| yolov3-tiny | 416 | 0.2695 | 0.2692 | 0.2378 Darknet |
| yolov4-tiny | 416 | 0.5064 | 0.5073 | 0.4604 Darknet |
| yolov7-tiny | 416 | 0.5865 | 0.5859 | 0.5208 Darknet |
| yolov4 | 608 | 0.7807 | 0.7821 | 0.6924 Darknet |

## Results

### Training beside Ultralytics, input 640

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 16 | 67.92 ms | FP32 | 69.75 ms | 1.03x (1.01 to 1.04) | SushiAI |
| yolov8n | 16 | 55.15 ms FP16 | FP16 † | 92.64 ms | 1.68x (1.65 to 1.69) | SushiAI |
| yolov8n | 16 | 55.15 ms FP16 | FP16, NHWC † | 324.09 ms | 5.88x (5.72 to 5.90) | SushiAI |
| yolo11n | 16 | 67.36 ms | FP32 | 71.14 ms | 1.06x (1.05 to 1.07) | SushiAI |
| yolo11n | 16 | 60.33 ms FP16 | FP16 † | 93.30 ms | 1.55x (1.53 to 1.57) | SushiAI |
| yolo11n | 16 | 60.33 ms FP16 | FP16, NHWC † | 320.15 ms | 5.31x (5.16 to 6.19) | SushiAI |

### Inference beside Ultralytics, input 640

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 2.58 ms | FP32 | 4.50 ms | 1.74x (1.68 to 1.76) | SushiAI |
| yolov8n | 1 | 2.58 ms | FP32, TorchScript | 3.01 ms | 1.17x (1.12 to 1.18) | SushiAI |
| yolov8n | 1 | 1.70 ms FP16 | FP16 | 4.86 ms | 2.85x (2.62 to 2.89) | SushiAI |
| yolov8n | 1 | 1.70 ms FP16 | FP16, NHWC † | 12.36 ms | 7.25x (6.33 to 7.37) | SushiAI |
| yolov8n | 16 | 22.76 ms | FP32 | 22.05 ms | 0.97x (0.93 to 1.00) | equal |
| yolov8n | 16 | 22.76 ms | FP32, TorchScript | 21.55 ms | 0.95x (0.91 to 0.97) | Ultralytics |
| yolov8n | 16 | 15.53 ms FP16 | FP16 | 15.28 ms | 0.98x (0.97 to 0.99) | Ultralytics |
| yolov8n | 16 | 15.53 ms FP16 | FP16, NHWC † | 21.46 ms | 1.38x (1.37 to 1.39) | SushiAI |
| yolo11n | 1 | 2.70 ms | FP32 | 5.73 ms | 2.12x (2.10 to 2.16) | SushiAI |
| yolo11n | 1 | 2.70 ms | FP32, TorchScript | 3.69 ms | 1.37x (1.35 to 1.47) | SushiAI |
| yolo11n | 1 | 2.04 ms FP16 | FP16 | 6.20 ms | 3.05x (2.98 to 3.08) | SushiAI |
| yolo11n | 1 | 2.04 ms FP16 | FP16, NHWC † | 10.45 ms | 5.14x (4.47 to 7.01) | SushiAI |
| yolo11n | 16 | 22.27 ms | FP32 | 21.94 ms | 0.99x (0.98 to 1.02) | equal |
| yolo11n | 16 | 22.27 ms | FP32, TorchScript | 21.25 ms | 0.95x (0.95 to 1.00) | equal |
| yolo11n | 16 | 16.82 ms FP16 | FP16 | 15.30 ms | 0.91x (0.91 to 0.94) | Ultralytics |
| yolo11n | 16 | 16.82 ms FP16 | FP16, NHWC † | 21.64 ms | 1.29x (1.27 to 1.32) | SushiAI |
| yolo26n | 1 | 2.91 ms | FP32 | 6.55 ms | 2.25x (2.16 to 2.31) | SushiAI |
| yolo26n | 1 | 2.91 ms | FP32, TorchScript | 4.17 ms | 1.43x (1.39 to 1.47) | SushiAI |
| yolo26n | 1 | 2.28 ms FP16 | FP16 | 6.96 ms | 3.06x (2.82 to 3.35) | SushiAI |
| yolo26n | 1 | 2.28 ms FP16 | FP16, NHWC † | 12.67 ms | 5.56x (3.62 to 5.71) | SushiAI |
| yolo26n | 16 | 22.54 ms | FP32 | 21.58 ms | 0.96x (0.94 to 0.97) | Ultralytics |
| yolo26n | 16 | 22.54 ms | FP32, TorchScript | 21.06 ms | 0.93x (0.92 to 0.94) | Ultralytics |
| yolo26n | 16 | 17.60 ms FP16 | FP16 | 15.16 ms | 0.86x (0.83 to 0.86) | Ultralytics |
| yolo26n | 16 | 17.60 ms FP16 | FP16, NHWC † | 21.02 ms | 1.19x (1.15 to 1.20) | SushiAI |

### The same runs without the copy of the output

The clock stops when the device is done, before the output goes back to the host.

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 2.48 ms | FP32 | 4.29 ms | 1.73x (1.67 to 1.74) | SushiAI |
| yolov8n | 1 | 2.48 ms | FP32, TorchScript | 2.80 ms | 1.13x (1.10 to 1.15) | SushiAI |
| yolov8n | 1 | 1.60 ms FP16 | FP16 | 4.72 ms | 2.94x (2.70 to 2.98) | SushiAI |
| yolov8n | 1 | 1.60 ms FP16 | FP16, NHWC † | 11.84 ms | 7.39x (6.43 to 7.52) | SushiAI |
| yolov8n | 16 | 22.47 ms | FP32 | 19.58 ms | 0.87x (0.84 to 0.89) | Ultralytics |
| yolov8n | 16 | 22.47 ms | FP32, TorchScript | 19.11 ms | 0.85x (0.82 to 0.87) | Ultralytics |
| yolov8n | 16 | 15.24 ms FP16 | FP16 | 13.99 ms | 0.92x (0.91 to 0.93) | Ultralytics |
| yolov8n | 16 | 15.24 ms FP16 | FP16, NHWC † | 20.19 ms | 1.33x (1.31 to 1.34) | SushiAI |
| yolo11n | 1 | 2.54 ms | FP32 | 5.52 ms | 2.18x (2.10 to 2.22) | SushiAI |
| yolo11n | 1 | 2.54 ms | FP32, TorchScript | 3.47 ms | 1.37x (1.32 to 1.48) | SushiAI |
| yolo11n | 1 | 1.93 ms FP16 | FP16 | 6.06 ms | 3.14x (3.07 to 3.15) | SushiAI |
| yolo11n | 1 | 1.93 ms FP16 | FP16, NHWC † | 10.18 ms | 5.27x (4.63 to 7.13) | SushiAI |
| yolo11n | 16 | 22.04 ms | FP32 | 19.36 ms | 0.88x (0.88 to 0.91) | Ultralytics |
| yolo11n | 16 | 22.04 ms | FP32, TorchScript | 18.78 ms | 0.85x (0.85 to 0.89) | Ultralytics |
| yolo11n | 16 | 16.58 ms FP16 | FP16 | 14.04 ms | 0.85x (0.85 to 0.86) | Ultralytics |
| yolo11n | 16 | 16.58 ms FP16 | FP16, NHWC † | 20.36 ms | 1.23x (1.21 to 1.23) | SushiAI |
| yolo26n | 1 | 2.80 ms | FP32 | 6.34 ms | 2.26x (2.16 to 2.31) | SushiAI |
| yolo26n | 1 | 2.80 ms | FP32, TorchScript | 3.96 ms | 1.41x (1.35 to 1.45) | SushiAI |
| yolo26n | 1 | 2.21 ms FP16 | FP16 | 6.82 ms | 3.08x (3.06 to 3.38) | SushiAI |
| yolo26n | 1 | 2.21 ms FP16 | FP16, NHWC † | 12.18 ms | 5.50x (3.71 to 5.65) | SushiAI |
| yolo26n | 16 | 22.29 ms | FP32 | 19.13 ms | 0.86x (0.84 to 0.86) | Ultralytics |
| yolo26n | 16 | 22.29 ms | FP32, TorchScript | 18.61 ms | 0.84x (0.82 to 0.84) | Ultralytics |
| yolo26n | 16 | 17.37 ms FP16 | FP16 | 13.89 ms | 0.80x (0.77 to 0.80) | Ultralytics |
| yolo26n | 16 | 17.37 ms FP16 | FP16, NHWC † | 19.73 ms | 1.14x (1.10 to 1.14) | SushiAI |

### Training beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov4-tiny | 16 | 416 | 45.53 ms | FP32 | 57.00 ms | 1.25x (1.12 to 1.45) | SushiAI |
| yolov7-tiny | 16 | 416 | 73.36 ms | FP32 | 107.00 ms | 1.46x (1.43 to 1.47) | SushiAI |
| yolov4 | 4 | 608 | 201.87 ms | FP32 | 198.00 ms | 0.98x (0.95 to 0.99) | Darknet |

### Inference beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov3-tiny | 1 | 416 | 1.28 ms | FP32 | 1.28 ms | 1.00x (0.93 to 1.04) | equal |
| yolov3-tiny | 1 | 416 | 0.93 ms FP16 | FP16 | 1.33 ms | 1.44x (1.36 to 1.46) | SushiAI |
| yolov4-tiny | 1 | 416 | 1.54 ms | FP32 | 1.69 ms | 1.10x (1.08 to 1.15) | SushiAI |
| yolov4-tiny | 1 | 416 | 0.93 ms FP16 | FP16 | 1.89 ms | 2.02x (2.00 to 2.05) | SushiAI |
| yolov7-tiny | 1 | 416 | 1.95 ms | FP32 | 3.66 ms | 1.88x (1.87 to 1.92) | SushiAI |
| yolov7-tiny | 1 | 416 | 1.46 ms FP16 | FP16 | 4.11 ms | 2.82x (2.75 to 2.94) | SushiAI |
| yolov4 | 1 | 608 | 14.93 ms | FP32 | 13.06 ms | 0.88x (0.87 to 0.88) | Darknet |
| yolov4 | 1 | 608 | 7.93 ms FP16 | FP16 | 11.35 ms | 1.43x (1.41 to 1.44) | SushiAI |

## Known gaps

| Case | Cause |
| --- | --- |
| 16 images beside Ultralytics, FP32 | Kernel time: without the copy of the output SushiAI is 12% to 14% behind. Its copy takes 0.3 ms of yolov8n's 22.8 against Ultralytics' 2.5 of 22.0, which brings two of the three models level. At one image PyTorch also pays for its Python calls: TorchScript, without them, saves 1.5 of yolov8n's 4.5 ms there and 0.5 of 22.0 ms at 16. |
| 16 images beside Ultralytics, FP16 | Kernel time again: without the copy SushiAI is 8% behind on yolov8n, 15% on yolo11n and 20% on yolo26n. The copy takes 0.3 ms against 1.3. |
| YOLOv4 at 608 beside Darknet, FP32 | Kernel time: nearly all of it is convolutions, at 8 to 10 TFLOP/s on average. Why cuDNN's are faster was not measured. |
