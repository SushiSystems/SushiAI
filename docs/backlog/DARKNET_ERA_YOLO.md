# Darknet era yolo

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-46 | P2 | unmeasured | Confirm weight-only decay against Darknet | a parity suite states a decay and matches Darknet, which decays convolution weights and neither biases nor batch norm scales |  |  |  | 2026-10-19 |
| B-50 | P2 | open | Delete the temporary Darknet checkout | the checkout outside the repository is gone, once the training tests pass |  |  |  | 2026-10-19 |
| B-192 | P2 | open | Find why the unpacked step of YOLOv3-tiny returns no tensors under load | Medium_DarknetYolov3TinyTraining.ThePlanOfTheStepChangesNoValue passes in 20 gating runs in a row, with its cause named |  | `modules/vision/darknet_training_cases/source/darknet_training.cpp` |  | 2026-11-24 |
| B-214 | P2 | blocked | ThePlanOfTheStepChangesNoValue fails under parallel load, unpacked has 0 tensors | B-192 is closed and the symptom is gone | B-192 | `modules/vision/darknet_training_cases/source/darknet_training.cpp` |  | 2026-11-24 |
| B-220 | P1 | decision | Rule which YOLOv4 head the 0.47 s step trained: anchor or anchor_free | The owner rules; PLAN decision 8, B-204 and the importer name the same head |  | `docs/agent/2026_11_25_HETEROGENEOUS_STEP/PLAN.md` |  | 2026-12-05 |
