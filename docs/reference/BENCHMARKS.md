# Benchmarks

**Describes:** `applications/benchmarks/detector_peers/`

SushiAI beside Ultralytics on PyTorch, and beside Darknet, on one NVIDIA GeForce RTX 3080 Ti. Both sides run the same
weights on the same images of COCO128. Lower times are better, and a ratio above 1.00x means SushiAI is faster.

## Summary

| Work | Against | Result |
| --- | --- | --- |
| Training, batch 16 at 640, FP32 | Ultralytics | Within 2%: yolov8n 0.98x, yolo11n 1.01x |
| One image at 640, FP32 | Ultralytics as it runs by default | SushiAI ahead on yolo11n (1.12x) and yolo26n (1.51x), behind on yolov8n (0.83x) |
| One image at 640, FP32 | Ultralytics exported to TorchScript | SushiAI behind on yolov8n (0.56x) and yolo11n (0.73x), equal on yolo26n |
| 16 images at 640, FP32 | Ultralytics | SushiAI behind on all three models, 0.56x to 0.66x |
| Training, batch 16 at 416, FP32 | Darknet with cuDNN | SushiAI ahead: yolov4-tiny 1.35x, yolov7-tiny 1.46x |
| One image at 416, FP32 | Darknet with cuDNN | SushiAI ahead on the three tiny models, 1.05x to 1.10x |
| YOLOv4 at 608, FP32 | Darknet with cuDNN | SushiAI behind: one image 0.64x, training 0.77x |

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
| SushiAI | Commit 67d02ff6 on SushiBLAS f9d35858 and SushiRuntime d90eb166, release build, intel-llvm |
| Ultralytics | 8.4.174 on PyTorch 2.14.1+cu126 and cuDNN 9.10.2 |
| Darknet | AlexeyAB's repository at 59596d7, CUDA 12.6 for `sm_86`, cuDNN 9.10.2, MSVC 14.44, release build |

SushiBLAS f9d35858 is not in a release yet: SushiAI's pinned v0.7.2 gives other numbers.

## Method

Each side of each case ran in five processes, taken in turn. A process takes 3 warm-up samples and 15 timed ones, and gives
their median. A cell is the median of the five, and the interval comes from resampling the five runs of both sides. An
interval that holds 1.00 is reported as equal.

- **Inference** starts with the batch in host memory and ends with the model's output in host memory. Decoding, suppression
  and reading the image are outside the clock on every side.
- **Training** is one step: copy of the batch, forward pass, loss, gradients and update. Reading and augmenting the images
  are outside the clock.

The sides differ in these ways:

- SushiAI copies back the raw box distributions, 144 values an anchor, for yolov8n and yolo11n. Ultralytics decodes the
  boxes on the device and copies back 84.
- SushiAI runs inference in FP32 only. The FP16 rows of a peer therefore stand beside SushiAI's FP32 time.
- SushiAI runs under its profiler, whose record holds the times. The peers are timed by a clock of their own.
- Darknet prints training times in steps of 1 ms, and its loader augments the images, so its loss is not comparable.
- The Darknet build holds a local patch that writes tensors to files when an environment variable asks; none was set.
- `torch.compile` could not run: it needs Triton, which this Windows environment does not have. TensorRT was not tried.

The driver lowers the card from 1665 MHz to 780 MHz or less after some seconds of load. Each row of `timings.csv` holds the
clock right after its run. Every run of the rows marked † ended at the lower clock, and the summary leaves those rows out.

### Same work on both sides

Every training step reads the same 16 images. After 18 steps in FP32 the loss is 43.70 on SushiAI and 44.62 on Ultralytics
for yolov8n, and 40.49 and 42.12 for yolo11n.

Each project's own code gives this mAP at IoU 0.5 over the 128 images. Their suppression and score limits differ, and what
each of them adds to the gap was not measured:

| Model | Input | SushiAI | Peer |
| --- | ---: | ---: | --- |
| yolov8n | 640 | 0.5877 | 0.6043 Ultralytics |
| yolo11n | 640 | 0.6680 | 0.6742 Ultralytics |
| yolo26n | 640 | 0.6363 | 0.6431 Ultralytics |
| yolov3-tiny | 416 | 0.2695 | 0.2378 Darknet |
| yolov4-tiny | 416 | 0.5064 | 0.4604 Darknet |
| yolov7-tiny | 416 | 0.5865 | 0.5208 Darknet |
| yolov4 | 608 | 0.7807 | 0.6924 Darknet |

## Results

### Training beside Ultralytics, input 640

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 16 | 71.37 ms | FP32 | 70.14 ms | 0.98x (0.98 to 0.99) | Ultralytics |
| yolov8n | 16 | 90.68 ms FP16 | FP16 † | 92.94 ms | 1.02x (1.01 to 1.03) | SushiAI |
| yolov8n | 16 | 90.68 ms FP16 | FP16, NHWC † | 324.12 ms | 3.57x (3.57 to 3.61) | SushiAI |
| yolo11n | 16 | 71.16 ms | FP32 | 71.72 ms | 1.01x (1.00 to 1.02) | SushiAI |
| yolo11n | 16 | 86.12 ms FP16 | FP16 † | 92.96 ms | 1.08x (1.07 to 1.08) | SushiAI |
| yolo11n | 16 | 86.12 ms FP16 | FP16, NHWC † | 373.63 ms | 4.34x (4.32 to 4.37) | SushiAI |

### Inference beside Ultralytics, input 640

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 5.34 ms | FP32 | 4.44 ms | 0.83x (0.77 to 0.88) | Ultralytics |
| yolov8n | 1 | 5.34 ms | FP32, TorchScript | 3.00 ms | 0.56x (0.52 to 0.60) | Ultralytics |
| yolov8n | 1 | 5.34 ms | FP16 | 4.79 ms | 0.90x (0.83 to 0.95) | Ultralytics |
| yolov8n | 1 | 5.34 ms | FP16, NHWC † | 12.49 ms | 2.34x (2.17 to 2.48) | SushiAI |
| yolov8n | 16 | 38.92 ms | FP32 | 22.25 ms | 0.57x (0.57 to 0.58) | Ultralytics |
| yolov8n | 16 | 38.92 ms | FP32, TorchScript | 21.68 ms | 0.56x (0.55 to 0.56) | Ultralytics |
| yolov8n | 16 | 38.92 ms | FP16 | 15.46 ms | 0.40x (0.39 to 0.40) | Ultralytics |
| yolov8n | 16 | 38.92 ms | FP16, NHWC † | 21.66 ms | 0.56x (0.55 to 0.56) | Ultralytics |
| yolo11n | 1 | 5.05 ms | FP32 | 5.68 ms | 1.12x (1.02 to 1.14) | SushiAI |
| yolo11n | 1 | 5.05 ms | FP32, TorchScript | 3.69 ms | 0.73x (0.67 to 0.75) | Ultralytics |
| yolo11n | 1 | 5.05 ms | FP16 | 6.04 ms | 1.19x (1.09 to 1.23) | SushiAI |
| yolo11n | 1 | 5.05 ms | FP16, NHWC † | 13.67 ms | 2.70x (1.81 to 2.83) | SushiAI |
| yolo11n | 16 | 39.47 ms | FP32 | 22.01 ms | 0.56x (0.55 to 0.56) | Ultralytics |
| yolo11n | 16 | 39.47 ms | FP32, TorchScript | 21.45 ms | 0.54x (0.54 to 0.55) | Ultralytics |
| yolo11n | 16 | 39.47 ms | FP16 | 15.47 ms | 0.39x (0.39 to 0.39) | Ultralytics |
| yolo11n | 16 | 39.47 ms | FP16, NHWC † | 21.70 ms | 0.55x (0.55 to 0.55) | Ultralytics |
| yolo26n | 1 | 4.22 ms | FP32 | 6.39 ms | 1.51x (1.45 to 1.54) | SushiAI |
| yolo26n | 1 | 4.22 ms | FP32, TorchScript | 4.26 ms | 1.01x (0.98 to 1.03) | equal |
| yolo26n | 1 | 4.22 ms | FP16 | 6.91 ms | 1.64x (1.60 to 1.67) | SushiAI |
| yolo26n | 1 | 4.22 ms | FP16, NHWC † | 13.39 ms | 3.17x (2.48 to 3.32) | SushiAI |
| yolo26n | 16 | 32.88 ms | FP32 | 21.83 ms | 0.66x (0.66 to 0.67) | Ultralytics |
| yolo26n | 16 | 32.88 ms | FP32, TorchScript | 21.25 ms | 0.65x (0.64 to 0.65) | Ultralytics |
| yolo26n | 16 | 32.88 ms | FP16 | 15.36 ms | 0.47x (0.47 to 0.47) | Ultralytics |
| yolo26n | 16 | 32.88 ms | FP16, NHWC † | 21.14 ms | 0.64x (0.64 to 0.65) | Ultralytics |

### The same runs without the copy of the output

The clock stops when the device is done, before the output goes back to the host.

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 4.00 ms | FP32 | 4.22 ms | 1.05x (1.04 to 1.08) | SushiAI |
| yolov8n | 1 | 4.00 ms | FP32, TorchScript | 2.79 ms | 0.70x (0.69 to 0.72) | Ultralytics |
| yolov8n | 1 | 4.00 ms | FP16 | 4.65 ms | 1.16x (1.14 to 1.18) | SushiAI |
| yolov8n | 1 | 4.00 ms | FP16, NHWC † | 12.00 ms | 3.00x (2.83 to 3.05) | SushiAI |
| yolov8n | 16 | 21.41 ms | FP32 | 19.75 ms | 0.92x (0.91 to 0.93) | Ultralytics |
| yolov8n | 16 | 21.41 ms | FP32, TorchScript | 19.24 ms | 0.90x (0.89 to 0.90) | Ultralytics |
| yolov8n | 16 | 21.41 ms | FP16 | 14.20 ms | 0.66x (0.66 to 0.66) | Ultralytics |
| yolov8n | 16 | 21.41 ms | FP16, NHWC † | 20.37 ms | 0.95x (0.94 to 0.96) | Ultralytics |
| yolo11n | 1 | 3.85 ms | FP32 | 5.47 ms | 1.42x (1.39 to 1.44) | SushiAI |
| yolo11n | 1 | 3.85 ms | FP32, TorchScript | 3.47 ms | 0.90x (0.87 to 0.92) | Ultralytics |
| yolo11n | 1 | 3.85 ms | FP16 | 5.90 ms | 1.53x (1.49 to 1.57) | SushiAI |
| yolo11n | 1 | 3.85 ms | FP16, NHWC † | 13.18 ms | 3.42x (2.39 to 3.59) | SushiAI |
| yolo11n | 16 | 22.03 ms | FP32 | 19.55 ms | 0.89x (0.89 to 0.89) | Ultralytics |
| yolo11n | 16 | 22.03 ms | FP32, TorchScript | 18.96 ms | 0.86x (0.86 to 0.86) | Ultralytics |
| yolo11n | 16 | 22.03 ms | FP16 | 14.20 ms | 0.64x (0.64 to 0.65) | Ultralytics |
| yolo11n | 16 | 22.03 ms | FP16, NHWC † | 20.42 ms | 0.93x (0.92 to 0.93) | Ultralytics |
| yolo26n | 1 | 3.51 ms | FP32 | 6.18 ms | 1.76x (1.69 to 1.78) | SushiAI |
| yolo26n | 1 | 3.51 ms | FP32, TorchScript | 4.04 ms | 1.15x (1.13 to 1.17) | SushiAI |
| yolo26n | 1 | 3.51 ms | FP16 | 6.77 ms | 1.93x (1.92 to 1.95) | SushiAI |
| yolo26n | 1 | 3.51 ms | FP16, NHWC † | 12.90 ms | 3.68x (2.91 to 3.85) | SushiAI |
| yolo26n | 16 | 22.30 ms | FP32 | 19.34 ms | 0.87x (0.87 to 0.87) | Ultralytics |
| yolo26n | 16 | 22.30 ms | FP32, TorchScript | 18.80 ms | 0.84x (0.84 to 0.85) | Ultralytics |
| yolo26n | 16 | 22.30 ms | FP16 | 14.09 ms | 0.63x (0.63 to 0.63) | Ultralytics |
| yolo26n | 16 | 22.30 ms | FP16, NHWC † | 19.83 ms | 0.89x (0.89 to 0.91) | Ultralytics |

### Training beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov4-tiny | 16 | 416 | 46.05 ms | FP32 | 62.00 ms | 1.35x (1.33 to 1.37) | SushiAI |
| yolov7-tiny | 16 | 416 | 74.67 ms | FP32 | 109.00 ms | 1.46x (1.43 to 1.47) | SushiAI |
| yolov4 | 4 | 608 | 249.10 ms | FP32 | 192.00 ms | 0.77x (0.77 to 0.78) | Darknet |

### Inference beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov3-tiny | 1 | 416 | 1.19 ms | FP32 | 1.29 ms | 1.08x (1.05 to 1.09) | SushiAI |
| yolov3-tiny | 1 | 416 | 1.19 ms | FP16 | 1.34 ms | 1.13x (1.09 to 1.15) | SushiAI |
| yolov4-tiny | 1 | 416 | 1.63 ms | FP32 | 1.72 ms | 1.05x (1.04 to 1.06) | SushiAI |
| yolov4-tiny | 1 | 416 | 1.63 ms | FP16 | 1.97 ms | 1.21x (1.20 to 1.27) | SushiAI |
| yolov7-tiny | 1 | 416 | 3.35 ms | FP32 | 3.68 ms | 1.10x (1.07 to 1.12) | SushiAI |
| yolov7-tiny | 1 | 416 | 3.35 ms | FP16 | 4.15 ms | 1.24x (1.21 to 1.26) | SushiAI |
| yolov4 | 1 | 608 | 20.43 ms | FP32 | 13.12 ms | 0.64x (0.64 to 0.65) | Darknet |
| yolov4 | 1 | 608 | 20.43 ms | FP16 | 11.41 ms | 0.56x (0.55 to 0.56) | Darknet |

## Known gaps

| Case | Cause |
| --- | --- |
| 16 images beside Ultralytics | The copy of the output takes 17.5 ms of yolov8n's 38.9 ms, against 2.5 ms on Ultralytics. Without it SushiAI is 8% to 13% behind in FP32. |
| One image of yolov8n beside Ultralytics | The copy of the output takes 1.3 ms against 0.2 ms. Without it SushiAI is ahead of the default Ultralytics, 1.05x. |
| One image beside TorchScript | Cause not measured. |
| YOLOv4 at 608 beside Darknet | Cause not measured. Its training recording passes the 1 GiB limit on recorded scratch memory, so the step runs as a chain of tasks. |
| FP16 inference | SushiAI has no FP16 inference. |
