# modules/vision/detect/include/SushiAI/vision/detect/iou.hpp

## intersection_over_union, complete_iou

Both take two boxes as `x1 y1 x2 y2`. `intersection_over_union` is the area the boxes share over the
area they cover together. `complete_iou` is the measure of Zheng et al., *Distance-IoU Loss* (AAAI
2020), section 3.4:

```text
CIoU  = IoU - d^2 / c^2 - w * v
v     = 4 / pi^2 * (atan(w2 / h2) - atan(w1 / h1))^2
w     = v / ((1 - IoU) + v)
```

`d` is the distance of the two centres and `c` the diagonal of the smallest box that holds both.

Every division has a floor: a divisor below `K_IOU_EPS`, 1e-7, is taken as that. The divisors are
the covered area, `c^2`, the two heights and the sum in `w`. A degenerate box therefore gives a
finite value, 0 against itself, and a pair of ordinary boxes is divided by its exact area. The
arithmetic is float32 throughout.

## elementwise_iou, elementwise_complete_iou, pairwise_iou

The elementwise forms measure row i of one `[N, 4]` array against row i of another. `pairwise_iou`
measures every row of the first against every row of the second and writes `[N, M]`, the first array
along the rows. An array of another size stops the process.
