# Benchmarks

**Describes:** `applications/benchmarks/detector_peers/`

SushiAI beside Ultralytics on PyTorch, and beside Darknet, on one NVIDIA GeForce RTX 3080 Ti. Both sides run the same
weights on the same images of COCO128. Lower times are better, and a ratio above 1.00x means SushiAI is faster.

## Summary

| Work | Against | Result |
| --- | --- | --- |
| One image at 640 | Ultralytics as it runs by default | SushiAI ahead on all three models: 1.73x to 2.18x in FP32, 2.64x to 3.19x in FP16 |
| One image at 640, FP32 | Ultralytics exported to TorchScript | SushiAI ahead, 1.17x to 1.42x |
| 16 images at 640 | Ultralytics | SushiAI behind on all three models: 0.91x to 0.92x in FP32, 0.82x to 0.87x in FP16 |
| Training, batch 16 at 640, FP32 | Ultralytics | SushiAI ahead: yolov8n 1.03x, yolo11n 1.07x |
| One image at 416 | Darknet with cuDNN | SushiAI ahead on the three tiny models: 1.22x to 2.12x in FP32, 1.76x to 3.38x in FP16 |
| Training, batch 16 at 416, FP32 | Darknet with cuDNN | SushiAI ahead: yolov4-tiny 1.27x, yolov7-tiny 1.47x |
| YOLOv4 at 608 | Darknet with cuDNN | One image: behind in FP32 (0.89x), ahead in FP16 (1.49x). Training in FP32: behind, 0.95x |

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
| SushiAI | Commit ccee83f1 on SushiBLAS 4f2e8f17 and SushiRuntime d90eb166, release build, intel-llvm |
| Ultralytics | 8.4.174 on PyTorch 2.14.1+cu126 and cuDNN 9.10.2 |
| Darknet | AlexeyAB's repository at 59596d7, CUDA 12.6 for `sm_86`, cuDNN 9.10.2, MSVC 14.44, release build |

SushiBLAS 4f2e8f17 is not in a release yet: SushiAI's pinned v0.7.2 gives other numbers.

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
- SushiAI's FP16 inference keeps the first layer and the outputs in FP32. Ultralytics returns its output in FP16, half the
  bytes of a value.
- A peer's FP16 rows stand beside SushiAI's FP16 time, and its FP32 rows beside the FP32 time.
- SushiAI runs under its profiler, whose record holds the times. The peers are timed by a clock of their own.
- Darknet prints training times in steps of 1 ms, and its loader augments the images, so its loss is not comparable.
- The Darknet build holds a local patch that writes tensors to files when an environment variable asks; none was set.
- `torch.compile` could not run: it needs Triton, which this Windows environment does not have. TensorRT was not tried.

The driver lowers the card from 1665 MHz to 780 MHz or less after some seconds of load. Each row of `timings.csv` holds the
clock right after its run. Every run of the rows marked † ended at the lower clock, and the summary leaves those rows out.
Three of Darknet's five YOLOv4 training runs ended at the lower clock too; they took as long as the other two.

Two of SushiAI's 135 runs gave no reading, one of yolov4-tiny in FP32 and one of yolov7-tiny in FP16. The profiler filed a
read under the batch before it, and the harness did not look there; it does now. Those two cells are medians of four runs.

### Same work on both sides

Every training step reads the same 16 images. After 18 steps in FP32 the loss is 43.70 on SushiAI and 44.62 on Ultralytics
for yolov8n, and 40.49 and 42.12 for yolo11n.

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
| yolov8n | 16 | 68.22 ms | FP32 | 70.23 ms | 1.03x (1.03 to 1.04) | SushiAI |
| yolov8n | 16 | 55.12 ms FP16 | FP16 † | 92.50 ms | 1.68x (1.67 to 1.69) | SushiAI |
| yolov8n | 16 | 55.12 ms FP16 | FP16, NHWC † | 323.06 ms | 5.86x (5.82 to 5.93) | SushiAI |
| yolo11n | 16 | 67.24 ms | FP32 | 71.79 ms | 1.07x (1.06 to 1.07) | SushiAI |
| yolo11n | 16 | 60.27 ms FP16 | FP16 † | 93.75 ms | 1.56x (1.54 to 1.56) | SushiAI |
| yolo11n | 16 | 60.27 ms FP16 | FP16, NHWC † | 315.27 ms | 5.23x (5.12 to 6.20) | SushiAI |

### Inference beside Ultralytics, input 640

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 2.59 ms | FP32 | 4.48 ms | 1.73x (1.63 to 1.79) | SushiAI |
| yolov8n | 1 | 2.59 ms | FP32, TorchScript | 3.02 ms | 1.17x (1.10 to 1.18) | SushiAI |
| yolov8n | 1 | 1.82 ms FP16 | FP16 | 4.80 ms | 2.64x (2.49 to 2.68) | SushiAI |
| yolov8n | 1 | 1.82 ms FP16 | FP16, NHWC † | 12.48 ms | 6.85x (6.07 to 6.89) | SushiAI |
| yolov8n | 16 | 24.51 ms | FP32 | 22.22 ms | 0.91x (0.90 to 0.91) | Ultralytics |
| yolov8n | 16 | 24.51 ms | FP32, TorchScript | 21.70 ms | 0.89x (0.88 to 0.89) | Ultralytics |
| yolov8n | 16 | 17.79 ms FP16 | FP16 | 15.42 ms | 0.87x (0.86 to 0.87) | Ultralytics |
| yolov8n | 16 | 17.79 ms FP16 | FP16, NHWC † | 21.70 ms | 1.22x (1.21 to 1.22) | SushiAI |
| yolo11n | 1 | 2.79 ms | FP32 | 5.68 ms | 2.04x (1.99 to 2.06) | SushiAI |
| yolo11n | 1 | 2.79 ms | FP32, TorchScript | 3.75 ms | 1.35x (1.30 to 1.38) | SushiAI |
| yolo11n | 1 | 2.10 ms FP16 | FP16 | 6.12 ms | 2.91x (2.84 to 2.94) | SushiAI |
| yolo11n | 1 | 2.10 ms FP16 | FP16, NHWC † | 10.17 ms | 4.83x (4.47 to 6.75) | SushiAI |
| yolo11n | 16 | 24.09 ms | FP32 | 22.02 ms | 0.91x (0.91 to 0.92) | Ultralytics |
| yolo11n | 16 | 24.09 ms | FP32, TorchScript | 21.40 ms | 0.89x (0.89 to 0.90) | Ultralytics |
| yolo11n | 16 | 18.94 ms FP16 | FP16 | 15.47 ms | 0.82x (0.82 to 0.82) | Ultralytics |
| yolo11n | 16 | 18.94 ms FP16 | FP16, NHWC † | 21.73 ms | 1.15x (1.13 to 1.16) | SushiAI |
| yolo26n | 1 | 2.96 ms | FP32 | 6.46 ms | 2.18x (2.13 to 2.23) | SushiAI |
| yolo26n | 1 | 2.96 ms | FP32, TorchScript | 4.22 ms | 1.42x (1.39 to 1.46) | SushiAI |
| yolo26n | 1 | 2.19 ms FP16 | FP16 | 6.98 ms | 3.19x (3.14 to 3.21) | SushiAI |
| yolo26n | 1 | 2.19 ms FP16 | FP16, NHWC † | 9.85 ms | 4.51x (4.15 to 5.85) | SushiAI |
| yolo26n | 16 | 23.77 ms | FP32 | 21.76 ms | 0.92x (0.91 to 0.92) | Ultralytics |
| yolo26n | 16 | 23.77 ms | FP32, TorchScript | 21.26 ms | 0.89x (0.89 to 0.90) | Ultralytics |
| yolo26n | 16 | 18.74 ms FP16 | FP16 | 15.36 ms | 0.82x (0.82 to 0.82) | Ultralytics |
| yolo26n | 16 | 18.74 ms FP16 | FP16, NHWC † | 21.15 ms | 1.13x (1.12 to 1.15) | SushiAI |

### The same runs without the copy of the output

The clock stops when the device is done, before the output goes back to the host.

| Model | Batch | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| yolov8n | 1 | 2.33 ms | FP32 | 4.26 ms | 1.83x (1.74 to 1.90) | SushiAI |
| yolov8n | 1 | 2.33 ms | FP32, TorchScript | 2.81 ms | 1.21x (1.15 to 1.22) | SushiAI |
| yolov8n | 1 | 1.57 ms FP16 | FP16 | 4.65 ms | 2.96x (2.76 to 3.02) | SushiAI |
| yolov8n | 1 | 1.57 ms FP16 | FP16, NHWC † | 11.99 ms | 7.62x (6.72 to 7.66) | SushiAI |
| yolov8n | 16 | 21.46 ms | FP32 | 19.75 ms | 0.92x (0.92 to 0.93) | Ultralytics |
| yolov8n | 16 | 21.46 ms | FP32, TorchScript | 19.25 ms | 0.90x (0.89 to 0.91) | Ultralytics |
| yolov8n | 16 | 14.76 ms FP16 | FP16 | 14.16 ms | 0.96x (0.96 to 0.96) | Ultralytics |
| yolov8n | 16 | 14.76 ms FP16 | FP16, NHWC † | 20.43 ms | 1.38x (1.38 to 1.39) | SushiAI |
| yolo11n | 1 | 2.51 ms | FP32 | 5.46 ms | 2.18x (2.12 to 2.20) | SushiAI |
| yolo11n | 1 | 2.51 ms | FP32, TorchScript | 3.53 ms | 1.41x (1.35 to 1.44) | SushiAI |
| yolo11n | 1 | 1.86 ms FP16 | FP16 | 5.99 ms | 3.22x (3.14 to 3.25) | SushiAI |
| yolo11n | 1 | 1.86 ms FP16 | FP16, NHWC † | 9.89 ms | 5.33x (4.98 to 7.39) | SushiAI |
| yolo11n | 16 | 20.86 ms | FP32 | 19.54 ms | 0.94x (0.93 to 0.94) | Ultralytics |
| yolo11n | 16 | 20.86 ms | FP32, TorchScript | 18.94 ms | 0.91x (0.90 to 0.91) | Ultralytics |
| yolo11n | 16 | 15.90 ms FP16 | FP16 | 14.21 ms | 0.89x (0.89 to 0.89) | Ultralytics |
| yolo11n | 16 | 15.90 ms FP16 | FP16, NHWC † | 20.41 ms | 1.28x (1.27 to 1.30) | SushiAI |
| yolo26n | 1 | 2.74 ms | FP32 | 6.25 ms | 2.28x (2.23 to 2.33) | SushiAI |
| yolo26n | 1 | 2.74 ms | FP32, TorchScript | 4.00 ms | 1.46x (1.42 to 1.49) | SushiAI |
| yolo26n | 1 | 2.02 ms FP16 | FP16 | 6.84 ms | 3.39x (3.33 to 3.41) | SushiAI |
| yolo26n | 1 | 2.02 ms FP16 | FP16, NHWC † | 9.57 ms | 4.74x (4.42 to 6.09) | SushiAI |
| yolo26n | 16 | 21.97 ms | FP32 | 19.29 ms | 0.88x (0.88 to 0.88) | Ultralytics |
| yolo26n | 16 | 21.97 ms | FP32, TorchScript | 18.82 ms | 0.86x (0.85 to 0.86) | Ultralytics |
| yolo26n | 16 | 16.92 ms FP16 | FP16 | 14.09 ms | 0.83x (0.83 to 0.84) | Ultralytics |
| yolo26n | 16 | 16.92 ms FP16 | FP16, NHWC † | 19.84 ms | 1.17x (1.17 to 1.20) | SushiAI |

### Training beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov4-tiny | 16 | 416 | 45.55 ms | FP32 | 58.00 ms | 1.27x (1.25 to 1.36) | SushiAI |
| yolov7-tiny | 16 | 416 | 73.52 ms | FP32 | 108.00 ms | 1.47x (1.39 to 1.47) | SushiAI |
| yolov4 | 4 | 608 | 202.34 ms | FP32 | 192.00 ms | 0.95x (0.94 to 0.95) | Darknet |

### Inference beside Darknet

| Model | Batch | Input | SushiAI | Peer runs in | Peer | Peer / SushiAI (95% interval) | Faster |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |
| yolov3-tiny | 1 | 416 | 1.07 ms | FP32 | 1.30 ms | 1.22x (1.17 to 1.23) | SushiAI |
| yolov3-tiny | 1 | 416 | 0.76 ms FP16 | FP16 | 1.33 ms | 1.76x (1.73 to 1.81) | SushiAI |
| yolov4-tiny | 1 | 416 | 1.34 ms | FP32 | 1.71 ms | 1.28x (1.27 to 1.29) | SushiAI |
| yolov4-tiny | 1 | 416 | 0.77 ms FP16 | FP16 | 1.90 ms | 2.47x (2.45 to 2.49) | SushiAI |
| yolov7-tiny | 1 | 416 | 1.73 ms | FP32 | 3.67 ms | 2.12x (2.11 to 2.14) | SushiAI |
| yolov7-tiny | 1 | 416 | 1.21 ms FP16 | FP16 | 4.10 ms | 3.38x (3.25 to 3.41) | SushiAI |
| yolov4 | 1 | 608 | 14.71 ms | FP32 | 13.13 ms | 0.89x (0.89 to 0.89) | Darknet |
| yolov4 | 1 | 608 | 7.64 ms FP16 | FP16 | 11.42 ms | 1.49x (1.49 to 1.50) | SushiAI |

## Known gaps

| Case | Cause |
| --- | --- |
| 16 images beside Ultralytics, FP32 | Kernel time: without the copy of the output SushiAI is 6% to 12% behind. At one image PyTorch also pays for its Python calls: TorchScript, without them, saves 1.5 of yolov8n's 4.5 ms there and 0.5 of 22.2 ms at 16. |
| 16 images beside Ultralytics, FP16 | The output is three times the bytes: 144 FP32 values an anchor against 84 in FP16. Its copy takes 3.0 ms of yolov8n's 17.8, against 1.3. Without it SushiAI is 4% behind on yolov8n, 11% on yolo11n and 17% on yolo26n. |
| YOLOv4 at 608 beside Darknet, FP32 | Kernel time: nearly all of it is convolutions, at 8 to 10 TFLOP/s on average. Why cuDNN's are faster was not measured. |
