# Memory planning speed

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-103 | P1 | open | Make the one-batch overfit of YOLOv7 hold | `Large_DarknetYolov7Training.TheCostOfOneBatchFallsUnderATenth` passes, the cause of the instability found and the bound ruled by the owner |  |  |  | 2026-10-19 |
| B-217 | P1 | open | YOLOv4 release training fails with CUDA_ERROR_ILLEGAL_ADDRESS in epoch 2, 1 run of 6 | a limitation chosen on purpose; the detail file gives the reason |  |  |  | 2026-11-25 |
| B-218 | P1 | open | Fuse batch norm into one forward and one backward task | A YOLOv4 step records at most two tasks per batch-norm layer per pass, and the step time is reported beside 486 ms |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-12-05 |
