# modules/vision/detect/include/SushiAI/vision/detect/detection_row.hpp

## Detection rows

Both postprocess paths write a detection as six values: the corners `x1 y1 x2 y2` in input pixels,
the score, and the class index stored as a float. `K_DETECTION_SCORE` and `K_DETECTION_CLASS` name
the last two columns.

`K_MAX_DETECTIONS` is 300, the rows per image validation keeps. `K_VALIDATION_CONFIDENCE` is 0.001,
the score a row must exceed to enter validation. The floor is low because average precision
integrates over every confidence.
