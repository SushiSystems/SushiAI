# Imaging rules

Detail page for [DATASETS](README.md) phase 17. It states what thirteen units of
`modules/vision/imaging` compute and where each rule comes from.

## Why these units are written anew

The pages of these units cite lines of Ultralytics, which is licensed under the AGPL-3.0, for the
behaviour they match. SushiAI is under the Apache License 2.0. The rules below come from papers,
from arithmetic or from SushiAI itself, and the code is written from them.

| The author reads | The author does not open |
| --- | --- |
| This page and the papers it names | Ultralytics, in any version, and pages that quote its code |
| The headers of the units, for names and signatures | The `.cpp` and the `.md` of the thirteen units, and `modules/vision/imaging/README.md` |
| The tests of the units and every other unit of the module | The git history of those files |

Where a header or a test disagrees with this page, the page holds, and the header, the test and
the unit's page change in the same commit.

## The units

| Unit | Rule from |
| --- | --- |
| `labels` | The Darknet label layout; the checks are SushiAI's |
| `label_set`, `boxes` | Arithmetic; the filter is SushiAI's |
| `polygon` | Sutherland and Hodgman (1974), polygon clipping |
| `letterbox`, `fit_within` of `resize` | Arithmetic |
| `rectangle` | Grouping by aspect ratio; the batch shape is arithmetic |
| `affine`, `full_affine_transform` | Homogeneous transforms, Hartley and Zisserman (2004), chapter 2 |
| `mosaic`, `dataset_partners` | Bochkovskiy et al. (2020), YOLOv4; the placement is SushiAI's |
| `flip` | Arithmetic |
| `hsv` | Smith (1978), the hexcone model; the 8-bit ranges are those OpenCV documents |
| `partner_mixup_transform` | Zhang et al. (2019), bag of freebies for object detection |

The other units of the module stay. `resize` keeps its kernel, which follows OpenCV's documented
`INTER_LINEAR`; `random` is SplitMix64; `raw_cache` is SushiAI's own format; the three darknet
units follow Darknet, which is in the public domain.

## Rules every unit follows

- **Coordinates.** A pixel `(x, y)` is the point `(x, y)`, and an image of width `w` and height `h`
  spans `[0, w]` by `[0, h]`.
- **Draws.** A unit makes its draws in the order its settings declare the fields. A gate is drawn
  first, and a closed gate ends the draws of that unit. A setting that is refused draws nothing.
- **Rounding.** A value becomes a pixel count or a byte by rounding to the nearest, a half upwards.
- **Grey fill.** The default fill is 114, the ImageNet mean level of the three channels
  (0.449) times 255, rounded down.
- **Defaults.** The default numbers of the settings stay unless a section below names a new one.
  They are the numbers published model configurations state, and imported models were trained with
  them.

## Labels

One object per line, fields separated by spaces or tabs, lines ended by `\n`, `\r\n` or `\r`. A
line with no field is skipped, and a text without rows is a background image. The field count of a
row decides its kind, row by row, so one file may hold both kinds:

| Fields | Row |
| --- | --- |
| 5 | `class x_center y_center width height`, fractions of the image |
| 7 or more, odd | `class x1 y1 x2 y2 x3 y3 ...`, the vertices of a polygon |

Every other count is refused. The checks of a row:

- Each field is one whole finite decimal number a `float` holds. A nonzero value below the least
  normal `double` is refused, so that every standard library gives the same answer.
- The class has no fractional part and lies in `[0, class_count)`.
- A coordinate lies in `[-0.01, 1.01]`. A tool that writes the last pixel's index as an edge is one
  pixel off, which is at most 0.01 of a side of 100 pixels or more. A width or a height lies in
  `[0, 1.01]`; zero passes, since the dataset audit reports it.
- A polygon row's box is the bounds of its vertices, and the checks above apply to each vertex, not to
  the box.

A value inside the tolerance is stored as it is. A row equal to an earlier one in every value is
dropped, and the first keeps its place. A failure is `InvalidFile` and names the line.

## Boxes and label sets

The conversions, the scale, the translation, the clip and the area are the formulas of
`boxes.hpp`. The filter that decides whether a warped box is still a label changes:

```
keep(before, after) =  after.width > min_side  and  after.height > min_side
                       and area(before) > 0
                       and area(after) > min_area_ratio * area(before)
```

`before` is the box after the warp and before the clip. `CandidateFilter` loses `max_aspect_ratio`
and `epsilon`: the product needs no guard against a division by zero, and no source gives a reason to
drop a long box whose visible part passes the area test. A box of no area before the clip is dropped,
where it was kept.

An object with a polygon keeps its lower area ratio, 0.01 against 0.10. The box around a visible
polygon is exact, so a small part of the object is still a true label. A box alone may enclose, in
the part that stays, nothing of the object.

`clip_labels` clips each box with `clip_box` and each outline with `clip_outline`, and keeps every
object.

## Polygons

`clip_polygon(polygon, size)` is new: Sutherland and Hodgman's clip against the four half planes
`x >= 0`, `x <= w`, `y >= 0` and `y <= h`, in that order. For each edge from `a` to `b` it emits the
crossing when exactly one end is inside, then `b` when `b` is inside. A crossing is computed in
`double`, and its coordinate on the clipping line is that line's value. `visible_polygon_box` is the
bounds of the clipped polygon, or four zeros when nothing is left. A vertex on the border is inside,
and a result of fewer than three vertices is no polygon: it comes back empty. A polygon outside the
image with an edge on the border keeps that edge, of no area; the box filter drops the object.
`clip_outline(outline, size)` clips every part and drops the empty ones; `clip_labels` and the warps
call it.

Removed, with their tests:

| Name | Why |
| --- | --- |
| `K_POLYGON_POINTS`, `resampled_point_count`, `resample_polygon`, `resample_polygons` | The clip above is exact at any vertex count, so a polygon keeps the vertices of its file |
| `is_point_inside` | Nothing needs it once the clip finds the corners itself |
| `clamp_polygon`, `clamp_outline` | Moving an outside vertex to the border bends the edges beside it; the clip does not |

`subdivide_polygon(polygon, longest_edge)` is new. It splits each edge into the fewest equal pieces
of at most `longest_edge` each, the closing edge included. `ElasticTransform` calls it with
half the step of its grid before it moves the vertices, since a displacement field bends an edge
between two of them. A straight-line warp needs no such split.

## Fitting and letterboxing

`fit_within(original, target)` takes `r = min(target.height / height, target.width / width)` in
`double` and returns each side times `r`, rounded and held in `[1, target side]`. `plan_letterbox`
takes the same `r`, capped at 1 unless `scale_up`, and the same rounding, and refuses a side that
rounds to 0. The padding of an axis is `target - resized`; its half, rounded down, goes above or to
the left, and the rest below or to the right. Boxes and vertices move by `x * r + left` and
`y * r + top`.

## Rectangular batches

Validation images are sorted by rising `height / width`, equal ratios in dataset order, and cut
into batches. The shape of a batch holds every one of its images: with `fitted` the size
`fit_within` gives an image at a square of `image_size`, each side of the shape is

```
stride * ceil(largest fitted side of the batch / stride + pad)
```

A batch of images 480 high and 640 wide gets 512 by 672 at stride 32 and a pad of 0.5.

## The affine warp

A point is a column `(x, y, 1)`. The forward matrix is `M = T(tx, ty) S(s) C`, where `C` moves the
source centre `(w / 2, h / 2)` to the origin, `S` scales by `s` and `T` moves the origin to
`(tx, ty)`. The draws are `s` from `[1 - scale, 1 + scale)`, then `tx` and `ty`, each
`[0.5 - translate, 0.5 + translate)` times the output side.

An output pixel reads the source at `M^-1` of its position, computed in `double`, by the four
neighbours around it with the weights of `K_BILINEAR_WEIGHT_BITS`. A neighbour outside the source
counts as the border value.

A box maps by its corners. The label it gives is `clip_box` of the mapped box, kept by the filter
against the mapped box before the clip. An object with a polygon maps every vertex, is clipped by
`clip_outline`, takes the bounds of what is left as its box and goes through the polygon filter
against its own source box, mapped.

## The projective warp

`M = T(tx, ty) S(s) R(a) H(b) P(px, py) C`. `R` turns by `a`, `H` is the shear `x + tan(b) y`, and
`P` has the last row `(px, py, 1)`. A rotation, one shear and a scale give every linear map of equal
gain on both axes, by its QR factorisation, so the unit draws one shear where it drew two. The draws
are `s`, `tx`, `ty`, then `a` in `[-degrees, degrees)`, `b` in `[-shear, shear)`, and `px` and `py` in
`[-perspective, perspective)`.

A mapped point is divided by its third component. Where that component is not above zero the point
lies behind the view: an output pixel takes the border value, and an object with such a vertex or
corner is dropped. A box alone maps by its four corners and takes their bounds. Pixels are read
bilinearly and the mask by its nearest pixel, with the canvas's void value outside. The matrix is
`float`, as in the module's other warps of nine entries.

## Mosaic

The mosaic of YOLOv4 joins four training images around one point. The canvas is twice each side of
the training size. The draws are the gate, then the three partners, then the meeting point: `x` as
`w / 2 + index(w)` and `y` as `h / 2 + index(h)`, with whole divisions. The point lies in the middle
half of the canvas on each axis, so every quadrant is at least half a training side wide.

The patches are the sample at the top left, then the partners at the top right, the bottom left and
the bottom right. Each patch has the corner next to the point on it, which gives its offset, and one
rule places all four:

```
offset_x = x - patch width   for a left patch,   x   for a right one
canvas   = [offset, offset + patch side) cut to the canvas
patch    = canvas - offset
```

The rows follow the same rule with `y`. Labels move by the offset, are joined in patch order, clipped
to the canvas by `clip_labels`, and lose the boxes without area. `DatasetPartners` draws each partner
with `index(dataset size)`.

## Flip

A pixel column `x` comes from `w - 1 - x`. A box and a vertex mirror about the width: `x` becomes
`w - x`, and the two edges of a box change places. The one draw is the gate.

## Hue, saturation and value

With `V` the largest level, `m` the smallest and `d = V - m`, all in whole numbers and each division
rounded:

```
S = 255 d / V                        0 when V is 0
H = 30 (G - B) / d         when V = R
    60 + 30 (B - R) / d    when V = G, and not R
    120 + 30 (R - G) / d   otherwise          H modulo 180, 0 when d is 0
```

Back, with `i = H / 30`, `f = H mod 30`, `p = V (255 - S) / 255`,
`q = V (7650 - S f) / 7650` and `t = V (7650 - S (30 - f)) / 7650`:

| `i` | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| R G B | V t p | q V p | p V t | p q V | t p V | V p q |

A jitter draws three gains, each `uniform(-1, 1)` times its setting, for hue, saturation and value.
The hue table adds `round(180 * gain)` steps modulo 180. The other two multiply by `1 + gain`, round
and hold the result in `[0, 255]`; they truncated before. Three zero gains leave the image as it is.

## Mixing with a partner

Bag of freebies mixes two whole images without distorting either, keeps the boxes of both, and
finds a blend weight from a Beta distribution of parameters at or above 1 best, 1.5 in its table.
The partner is letterboxed to the canvas, and a canvas that is not RGB is refused. The partner is drawn
first, then the weight. The weight is Beta(k, k), drawn as the `k`-th smallest of
`2k - 1` uniform draws, which is that distribution exactly. A pixel is
`round(weight * sample + (1 - weight) * partner)`, and the partner's objects follow the sample's. `shape`,
the `k`, becomes 2 by default, the whole number next to the paper's 1.5; it was 32.

## What a user meets

- One seed gives other samples than before, since the draws and the roundings change.
- A label file may hold box rows and polygon rows together.
- A training file that sets no `shape` for `mixup` blends more widely.
- The names removed above leave the public headers, so the changelog lines are marked breaking.

## Tests

The oracle of a test is a number worked by hand from this page, or a property: a warp by the
identity changes nothing, a flip twice is the image, the clip of a polygon inside the image is that
polygon, and the area of a clipped convex polygon equals the integral of its indicator over the
image. No expected value comes from running Ultralytics or the unit itself.

## The comparison

When the units are done, someone who did not write them compares each new `.cpp` with the one it
replaces, as token sequences without comments. A shared run is written again when it states a rule in
words or an order this page does not fix. Signatures, setting checks, plan fields and loops over labels
are SushiAI's own form, which the public headers and the style of the repository give both authors; a
run of them stays.

## Sources

- Bochkovskiy, Wang and Liao (2020), "YOLOv4: Optimal Speed and Accuracy of Object Detection",
  arXiv 2004.10934.
- Hartley and Zisserman (2004), "Multiple View Geometry in Computer Vision", second edition.
- Smith (1978), "Color gamut transform pairs", SIGGRAPH.
- Sutherland and Hodgman (1974), "Reentrant polygon clipping", Communications of the ACM 17(1).
- Zhang, He, Zhang, Zhang, Xie and Li (2019), "Bag of Freebies for Training Object Detection Neural
  Networks", arXiv 1902.04103.
