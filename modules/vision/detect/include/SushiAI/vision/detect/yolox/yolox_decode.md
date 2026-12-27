# modules/vision/detect/include/SushiAI/vision/detect/yolox/yolox_decode.hpp

## YoloxLevel

One level of the head: its grid of `height` by `width` cells, its stride in input pixels, and three
outputs laid out NHWC.

| Output | Values per cell |
| --- | --- |
| `classes` | One logit per class |
| `boxes` | `p_x`, `p_y`, `p_w`, `p_h` |
| `objectness` | One logit |

## decode_yolox

YOLOX predicts one box per cell (Ge et al., 2021). The cell in column `g_x` and row `g_y` of a level
of stride `s` gives, in input pixels,

```
centre = ((g_x + p_x) s, (g_y + p_y) s)      size = (exp(p_w) s, exp(p_h) s)
score of class c = sigmoid(objectness) sigmoid(class logit c)
```

`YoloxDecoded` holds the boxes as `[B, A, 4]` centre and size, and the scores as `[B, A, C]`. The `A`
cells run level by level in the order the levels are given, and row by row within a level, which is
the order of `build_yolox_anchors`. A 640 by 640 input under strides 8, 16 and 32 has 8400 cells.

Every level is checked before anything is written. No level, a batch or a class count below 1, a grid
side below 1, a stride that is not finite and above 0, and an output of the wrong size return
`InvalidDescription`; the last three name the level. The result then keeps what it held.

A large `p_w` or `p_h` overflows to infinity here. `YoloxHostAssignment` refuses such a box before it
reaches the assigner.

## make_yolox_nms_config

Takes the score threshold and the suppression section of a `YoloxTask`: criterion, threshold and
distance exponent. Each cell gives its best class alone, and boxes of different classes do not
suppress each other. The remaining limits are the defaults of `NMSConfig`.

## select_yolox_detections

Decodes the levels and passes the result to `select_nms_detections` with those settings. It writes
one `[n, 6]` array per image, `x1 y1 x2 y2 score class`, the highest score first.
