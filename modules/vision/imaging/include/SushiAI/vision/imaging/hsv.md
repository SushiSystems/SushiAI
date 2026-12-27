# modules/vision/imaging/include/SushiAI/vision/imaging/hsv.hpp


The jitter moves the hue, the saturation and the value of every pixel by three drawn gains. The model
is Smith's hexcone (1978, "Color gamut transform pairs") in the 8-bit ranges OpenCV documents: a hue in
`[0, 180)` steps of two degrees, a saturation and a value in `[0, 255]`.

## plan_hsv

Three draws, in the order hue, saturation, value; each is `uniform(-1, 1)` times its gain, in `float`.

| `HSVSettings` | Default | Meaning |
| --- | --- | --- |
| `hue_gain` | 0.015 | Half-range of the shift, as a fraction of a full turn |
| `saturation_gain` | 0.7 | Half-range of the change of the factor on the saturation |
| `value_gain` | 0.4 | Half-range of the change of the factor on the value |

A gain that is negative or not finite returns `InvalidDescription` before any draw. Gains of zero still
draw three times, so the number of draws does not depend on the settings.

## make_hsv_tables

`round` gives the nearest whole number, a half upwards; the products are `double`.

```
hue[x]        = (x + round(180 * plan.hue)) modulo 180
saturation[x] = round(x * (1 + plan.saturation))   held in [0, 255]
value[x]      = round(x * (1 + plan.value))        held in [0, 255]
```

## to_hsv

With `V` the largest level, `m` the smallest and `d = V - m`, in whole numbers, each division rounded:

```
S = 255 d / V                        0 when V is 0
H = 30 (G - B) / d         when V = R
    60 + 30 (B - R) / d    when V = G, and not R
    120 + 30 (R - G) / d   otherwise          H modulo 180, 0 when d is 0
```

## to_rgb

With `i = H / 30`, `f = H mod 30`, `p = V (255 - S) / 255`, `q = V (7650 - S f) / 7650` and
`t = V (7650 - S (30 - f)) / 7650`, the last three rounded:

| `i` | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| R G B | V t p | q V p | p V t | p q V | t p V | V p q |

The code computes `p` as `V (7650 - 30 S) / 7650`, which is the same fraction. The two conversions do
not undo each other exactly: half a hue step alone moves a middle level by up to 4.25.

## apply_hsv

Each pixel of a three-channel image goes through `to_hsv`, the three tables and `to_rgb`. The image is
copied unchanged when it has another channel count or when `is_hsv_identity(plan)`: with three zero
gains the round trip would still change some colours. No label moves.
