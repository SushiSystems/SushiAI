# modules/vision/imaging/include/SushiAI/vision/imaging/flip.hpp


## plan_flip

One draw, `random.bernoulli(probability)`, decides whether an image is mirrored left to right.
`probability` is 0.5 by default. A probability outside `[0, 1]`, NaN included, and a size with a side
outside `[1, K_MAX_IMAGE_SIDE]` return `InvalidDescription` before the draw, so a refused call leaves
the generator as it was.

## apply_flip

With `w` the width of the source, a flip moves

| What | Becomes |
| --- | --- |
| The pixel at column `x` of the result | The source pixel at column `w - 1 - x`, channels in the same order |
| A vertex at `x` | `w - x` |
| A box `(x1, x2)` | `(w - x2, w - x1)`, so `x1` stays the smaller edge |

A pixel column has a whole index and a label coordinate is a point on `[0, w]`, which is why one
mirrors about `w - 1` and the other about `w`. Every `y` stays, and so do the classes and the order.

A plan without a flip copies the image and returns the labels as they are. An image of another size
than the plan's stops the process.
