# Memory planning speed

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-100 | P2 | open | Write the scratch rules of the rows that have none | the rows of `lowering/norm.cpp`, `loss.cpp`, `linalg.cpp` and `random.cpp` that call `LoweringContext::scratch()`, and the shared `ones()` tensors, have… |  |  |  | 2026-10-19 |
| B-101 | P2 | open | Find why a full-size training step leaves Darknet | a Darknet dump of each layer's output under batch statistics and a case that walks them show where YOLOv4 and YOLOv7 leave it |  |  |  | 2026-10-19 |
| B-102 | P2 | open | Close the step time against Darknet | a full-size step takes the time of a Darknet iteration on the same card |  |  |  | 2026-10-19 |
| B-103 | P2 | open | Make the one-batch overfit of YOLOv7 hold | `Large_DarknetYolov7Training.TheCostOfOneBatchFallsUnderATenth` passes, the cause of the instability found and the bound ruled by the owner |  |  |  | 2026-10-19 |
| B-104 | P2 | unmeasured | Measure where YOLOv3's training step leaves Darknet, layer by layer | a per-layer dump under batch statistics shows whether the difference grows over the 75 convolutions or enters at one |  |  |  | 2026-10-19 |
| B-105 | P2 | blocked | Feed a batch without two copies | a step writes the batch into the plan's input buffers without two `blas().copy()` calls | sushiruntime RW-59 |  |  | 2026-10-19 |
| B-203 | P2 | open | Split one training step by rows of the batch across a machine's device classes | TheSplitStepReachesTheGpuOnlyLoss passes: the last loss of a 6 + 2 GPU and CPU split of the tiny run is within 1e-3 of the GPU-only run's |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-11-26 |
| B-204 | P3 | open | Split the step of an anchor_free objective across device classes, so YOLOv4 can split | a YOLOv4 run with device_split on the GPU and the CPU reaches the unsplit loss within tolerance and its step is no slower than the GPU-only step |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-11-30 |
| B-217 | P3 | open | YOLOv4 release training fails with CUDA_ERROR_ILLEGAL_ADDRESS in epoch 2, 1 run of 6 | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-11-25 |
| B-218 | P1 | open | Fuse batch norm into one forward and one backward task | A YOLOv4 step records at most two tasks per batch-norm layer per pass, and the step time is reported beside 486 ms |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-12-05 |
| B-219 | P2 | open | Run im2col once per convolution in a training step | The backward pass reads the forward columns or needs none, and the step's im2col task count halves |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-12-05 |
