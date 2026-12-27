# modules/vision/imaging/include/SushiAI/vision/imaging/letterbox.hpp


A letterbox scales an image by one ratio until it fits a target and fills the rest with one level.
`plan_letterbox` computes every number, and the two `apply_letterbox` functions apply one plan to the
image and to its labels. Nothing is drawn.

## plan_letterbox

In `double`:

```
ratio   = min(target.height / source.height, target.width / source.width)
ratio   = min(ratio, 1)                       unless scale_up
resized = source side * ratio, rounded to the nearest, a half upwards
top     = floor((target.height - resized.height) / 2)     bottom = the rest
left    = floor((target.width - resized.width) / 2)       right  = the rest
```

`fit_within` uses the same ratio and the same rounding, so with `scale_up`, or for an image larger than
the target, `resized` is the size a training image is loaded at. `fit_within` holds a side at 1 pixel
where this function refuses it.

| `LetterboxSettings` | Default | Meaning |
| --- | --- | --- |
| `scale_up` | `false` | Allows a ratio above 1 |
| `padding_value` | 114 | The level of every padding byte: 0.449, the ImageNet mean level of the three channels, times 255, rounded down |

`InvalidDescription` is returned for a source or a target with a side outside `[1, K_MAX_IMAGE_SIDE]`,
and for a resized side that rounds to 0. `validate_letterbox` accepts every setting; it gives this
transform the function its neighbours have.

## apply_letterbox for an image

The image is resized into the rows of the destination by the kernel of `resize_bilinear`
([`resize.md`](resize.md)), or copied when `resized` is the source size. Every other byte is the
padding value. A source of another size than the plan's, and a plan whose paddings do not add up to
its target, stop the process.

## apply_letterbox for labels

With `r = float(ratio)`, `x` becomes `x * r + left` and `y` becomes `y * r + top` for each box edge and
each vertex. The classes and the order stay. Nothing is clipped or removed, so a box that reached
outside the image reaches into the padding.
