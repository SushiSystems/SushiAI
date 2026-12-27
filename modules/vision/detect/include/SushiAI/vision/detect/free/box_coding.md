# modules/vision/detect/include/SushiAI/vision/detect/free/box_coding.hpp

## decode_xyxy, decode_xywh

An anchor-free head writes a box as four distances from the anchor point: left, top, right and
bottom (Tian et al., *FCOS*, ICCV 2019). `decode_xyxy` subtracts the first two from the point and
adds the last two, which gives corners. `decode_xywh` converts that result to centre and size. The
one-to-many path decodes to centre and size and the one-to-one path to corners; the loss reads
corners for both.

The `[A, 2]` points repeat for every image: row `r` of `[B, A, 4]` uses point `r % A`. The output may
be the input. Results are in the units of the points, which is grid units throughout this module.

## encode_distances

The inverse of `decode_xyxy`. The distances are not clamped: a point outside its box has a negative
one.

## scale_boxes

Multiplies each box by the stride of its anchor, which takes it from grid units to pixels.

All four stop the process on arrays that do not cover the anchors a whole number of times.
