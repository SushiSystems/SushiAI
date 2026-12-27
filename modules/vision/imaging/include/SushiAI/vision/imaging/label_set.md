# modules/vision/imaging/include/SushiAI/vision/imaging/label_set.hpp


## LabelSet

The objects of one image in three lists of one length: a class, a box and an outline each. Index `i`
names one object in all three. `FileLabels` holds `NormalizedBox` and outlines in fractions of the
image, `Labels` holds `PixelBox` and outlines in pixels.

`add` and `keep_if` change the three lists together, and `box` and `outline` give one entry for
writing, so no member can leave the lists at different lengths. A constructor that receives lists of
different lengths stops the process and prints the three counts.

## The rules for a whole set

| Function | What it does to each object | Objects it removes |
| --- | --- | --- |
| `to_pixel_labels` | `to_pixel_box`; each vertex times the width and the height | None |
| `to_normalized_labels` | `to_normalized_box`; each vertex divided by the width and the height | None |
| `clip_labels` | `clip_box` and `clip_outline` | None |
| `remove_empty_boxes` | Reads `box_area` | Those whose area is not above 0 |

The arithmetic is `float`. A polygon keeps the vertices of its file: the clip is exact at any vertex
count.

`clip_labels` leaves an object outside the image in the set, with a box of no area and an outline of no
part. A caller that wants it gone calls `remove_empty_boxes` or its own filter.
