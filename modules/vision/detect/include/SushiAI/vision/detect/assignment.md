# modules/vision/detect/include/SushiAI/vision/detect/assignment.hpp

## Assignment

The targets an assigner writes for every anchor of a batch, at full shape. An anchor no box holds
has `foreground_mask` 0 and a row of zeros in `target_scores`; its label, index and box are those of
the image's ground-truth row 0, so every row holds values a loss can read before it masks them. With
no ground-truth rows at all the label is `num_classes` and the box is zero.
