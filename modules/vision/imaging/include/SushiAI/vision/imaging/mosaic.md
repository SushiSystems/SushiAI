# modules/vision/imaging/include/SushiAI/vision/imaging/mosaic.hpp


A mosaic joins four training images around one point, as YOLOv4 does (Bochkovskiy, Wang and Liao,
2020). Its canvas is twice each side of the training size, so at 640 by 640 it is 1280 by 1280.

## draw_mosaic

The draws come from one generator in this order:

| Draw | Value |
| --- | --- |
| Gate | `random.bernoulli(probability)`; 1 by default |
| Partners | `partners.choose(index, random)`, three dataset indices |
| Centre column | `w / 2 + random.index(w)`, with whole division |
| Centre row | `h / 2 + random.index(h)`, with whole division |

A closed gate ends the draws and leaves the partners and the centre at zero. The partner source is
asked only behind an open gate. With `DatasetPartners`, whose three indices are one draw each, an open
gate makes six draws and a closed one makes one.

The centre lies in the middle half of the canvas on each axis: from 320 to 959 at a side of 640, and
from 2 to 6 at a side of 5. Every quadrant is therefore at least half a training side wide.

A probability outside `[0, 1]`, NaN included, and a side outside `[1, 8192]` return
`InvalidDescription` before the first draw. Above 8192 the canvas would pass `K_MAX_IMAGE_SIDE`.

## plan_mosaic

Patch 0 is the sample and lies at the top left. The partners lie at the top right, the bottom left and
the bottom right. Each patch has the corner nearest the centre on it, and with `x` the centre column
one rule places it along the row:

| What | Left patches | Right patches |
| --- | --- | --- |
| `offset_x` | `x - patch width` | `x` |
| Canvas columns | `[offset_x, offset_x + patch width)` cut to the canvas | the same |
| Patch columns | canvas columns minus `offset_x` | the same |

Rows follow the same rule with the centre row and the patch heights. A patch that reaches past the
canvas loses the pixels farthest from the centre.

A patch size outside the bounds of an image returns `InvalidDescription` with the patch's number. A
draw with a closed gate or with a centre outside the canvas stops the process.

## apply_mosaic

The pixel form fills the canvas with `fill_value`, 114 by default, and copies each patch's rectangle
to its canvas rectangle. Nothing is resampled. Patches that disagree on the channel count return
`InvalidDescription`; a plan that does not fit the patches or the canvas stops the process.

The label form moves the boxes and polygons of each patch by its offsets and joins them in patch
order. `clip_labels` then cuts them to the canvas, and `remove_empty_boxes` drops the objects whose box
has no area left.
