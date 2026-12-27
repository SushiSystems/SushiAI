# modules/vision/detect/include/SushiAI/vision/detect/free/anchors.hpp

An anchor-free head predicts one box per cell of each feature level (Tian et al., *FCOS*, ICCV
2019). The cell's centre is the anchor the box is measured from.

## count_anchors

Returns the anchors over a list of levels, the sum of `height * width`. A level without cells or
with a stride that is not positive returns `InvalidDescription`. Every other unit sizes its
`[A, ...]` arrays by this count.

`K_POINT_VALUES` is 2, the width of an anchor point, x then y.

## make_anchors

Writes each cell's centre in grid units and the stride of its level. Levels come in order and cells
row by row, so anchor `h * W + w` of a level is element `[b, h, w, :]` of that level's NHWC output. A
centre is `K_GRID_CELL_OFFSET`, half a cell, past the cell's index. Strides are written as `[A]`, not
`[A, 1]`.

## scale_points

Multiplies each point by its stride, which gives the pixel position the assigner reads. The output
may be the input. `scale_points` stops the process on arrays that do not fit each other;
`check_scale_sizes` returns the same refusal as a `Status`.
