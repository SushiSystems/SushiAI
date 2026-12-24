# tests/vision/detect/yolox/test_yolox_anchors.cpp


Suites: `Small_YoloxAnchors`.

Tests `build_yolox_anchors` against cells worked by hand. No case needs a device.

### ListsCellsRowByRowLevelAfterLevel

A 2 by 2 grid of stride 8 and a 1 by 1 grid of stride 16 give five cells: column then row,
centres in pixels and the stride of each.
