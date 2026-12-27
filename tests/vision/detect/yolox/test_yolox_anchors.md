# tests/vision/detect/yolox/test_yolox_anchors.cpp


Suites: `Small_YoloxAnchors` and `Medium_YoloxAnchors`, whose case starts a child process.

Tests `build_yolox_anchors` against cells worked by hand. No case needs a device.

### ListsCellsRowByRowLevelAfterLevel

A 2 by 2 grid of stride 8 and a 1 by 1 grid of stride 16 give five cells: column then row,
centres in pixels and the stride of each.

### StopsOnALevelWithoutCellsOrStride

A grid of 2 by 0 and a stride of 0 each stop the process and are named.
