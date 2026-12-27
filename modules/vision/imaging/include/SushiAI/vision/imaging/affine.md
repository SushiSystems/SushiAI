# modules/vision/imaging/include/SushiAI/vision/imaging/affine.hpp


A random scale and translation, as a homogeneous transform (Hartley and Zisserman, 2004, chapter 2). A
point is a column `(x, y, 1)`.

## plan_affine

Three draws, in this order:

| Draw | Range |
| --- | --- |
| `scale` | `[1 - s, 1 + s)` with `s` the setting `scale`, 0.5 by default |
| `translate_x` | `[0.5 - t, 0.5 + t)` times the output width, with `t` the setting `translate`, 0.1 by default |
| `translate_y` | The same range times the output height |

The forward matrix is `M = T(translate_x, translate_y) S(scale) C`. `C` moves the source centre
`(w / 2, h / 2)` to the origin, `S` scales, and `T` moves the origin to the drawn point, so the centre
of the source lands on it. The product is a scale on the diagonal and

```
m[2] = scale * (-w / 2) + translate_x        m[5] = scale * (-h / 2) + translate_y
```

in `float`. `validate_affine` accepts a `scale` in `[0, 1)` and a `translate` in `[0, 0.5]`. Other
values, and a source or an output with a side outside `[1, K_MAX_IMAGE_SIDE]`, return
`InvalidDescription` before any draw.

## apply_affine for an image

Output pixel `(x, y)` reads the source at `((x - m[2]) / m[0], (y - m[5]) / m[4])`, in `double`. It
blends the four pixels around that position with the 11-bit weights of
[`resize.md`](resize.md), and a neighbour outside the source counts as `border_value`, 114 by default.
The edge of the source therefore fades into the border over one pixel.

The process stops for a source of another size than the plan's and for a matrix that is not the plan's
scale and a finite translation.

## apply_affine for labels

| Object | Warp | New box | Test |
| --- | --- | --- | --- |
| Without a polygon | Its two corners | `clip_box` of the warped box | `filter` |
| With polygons | Every vertex, then `clip_outline` | The bounds of what is left | `polygon_filter` |

Both tests are `is_box_candidate` ([`boxes.md`](boxes.md)) against the warped source box before the
clip. An object that fails is dropped and the others keep their order. The clip and the test are
`Detail::add_visible_object` in `modules/vision/imaging/source/visible_object.hpp`, which
`FullAffineTransform` uses too.
