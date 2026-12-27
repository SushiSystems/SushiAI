# modules/vision/imaging/include/SushiAI/vision/imaging/boxes.hpp


## NormalizedBox and PixelBox

A label file states a `NormalizedBox`: a centre and an extent as fractions of the image. The
transforms move a `PixelBox`: two corners in pixels. A pixel `(x, y)` is the point `(x, y)`, and an
image of width `w` and height `h` spans `[0, w]` by `[0, h]`.

| Function | Result, in `float` |
| --- | --- |
| `to_pixel_box` | `x1 = (x_center - width / 2) * w`, `x2 = (x_center + width / 2) * w`; `y` with `h` |
| `to_normalized_box` | `x_center = (x1 + x2) / 2 / w`, `width = (x2 - x1) / w`; `y` with `h` |
| `scale_box` | Each `x` times `scale_x`, each `y` times `scale_y` |
| `translate_box` | Each `x` plus `offset_x`, each `y` plus `offset_y` |
| `clip_box` | Each `x` held in `[0, w]`, each `y` in `[0, h]` |
| `box_area` | `(x2 - x1) * (y2 - y1)` |

Only `clip_box` clips. A box wholly outside the image collapses onto the nearest edge and has an area
of 0.

## CandidateFilter and is_box_candidate

A warp can push most of an object out of the image. `is_box_candidate` decides whether what remains
is a label:

```
keep(before, after) =  after.width > min_side  and  after.height > min_side
                       and area(before) > 0
                       and area(after) > min_area_ratio * area(before)
```

`before` is the box after the warp and before the clip, `after` the part the image shows. Every
comparison is strict. The area test is a product, so a `before` of no area divides nothing; such a box
is dropped.

| Field | Default |
| --- | --- |
| `min_side` | 2 pixels |
| `min_area_ratio` | 0.10; `make_polygon_filter` sets `K_POLYGON_MIN_AREA_RATIO`, 0.01 |

An object with a polygon keeps the lower ratio. The box around the visible part of a polygon is
exact, so a small part of the object is still a true label. A box alone may enclose, in the part that
stays, nothing of the object.
