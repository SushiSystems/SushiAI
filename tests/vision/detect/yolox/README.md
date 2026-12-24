# tests/vision/detect/yolox

The test sources kept in this folder. The suite prefix of a case gives its ctest label.

| File | Tests |
| --- | --- |
| `test_simota_assigner.cpp` | Tests SimOTAAssigner on a row of cells whose candidates and costs are worked by hand. |
| `test_simota_config.cpp` | Tests the values the SimOTA settings accept and refuse. |
| `test_yolox_anchors.cpp` | Tests the joined cells of the levels of a YOLOX head. |
| `test_yolox_decode.cpp` | Tests the decoding of a YOLOX head's outputs against boxes and scores worked by hand. |
| `test_yolox_head_contract.cpp` | Tests the port names and the objectness prior of the YOLOX head contract. |
| `test_yolox_layout.cpp` | Tests the grids, strides and counts derived from the port extents of a YOLOX head. |
| `test_yolox_target_leaves.cpp` | Tests the YOLOX cells and the loss arrays built from a hand-made assignment. |
| `test_yolox_task.cpp` | Tests that a YOLOX task and its task section convert both ways and name a bad key. |
