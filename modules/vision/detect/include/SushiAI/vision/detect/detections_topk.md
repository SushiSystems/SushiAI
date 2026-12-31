# modules/vision/detect/include/SushiAI/vision/detect/detections_topk.hpp

A one-to-one head trains each object against one anchor, so its output needs no suppression. The
functions here turn it into detections. `select_top_detections` writes a fixed `[B, k, 6]` array;
`keep_confident_detections`, like `select_nms_detections`, writes one row array per image, because
the counts differ between images.

## count_top_detections

Returns the rows per image, `k`, the smaller of the limit and the anchor count, or
`InvalidDescription` for an extent or a limit that is not positive.

## select_top_detections

Takes `[B, A, 4]` corner boxes in pixels and `[B, A, C]` probabilities. The `k` anchors with the
highest best-class score lead; their `k * C` scores are ranked together and the `k` best become the
rows, highest first. One anchor can supply several rows. Equal scores keep the lower anchor, then
the lower class. An array that does not hold the size the shape and the limit give returns
`InvalidDescription`.

The second form takes `LabelledBoxes`, a row for each anchor and class a decoder let through. It keeps
the best `max_detections` rows of each image and writes them as corners, one array per image. Given
every pair above a floor, it finds the rows the first form followed by the filter at that floor finds:
a pair among the `k` best belongs to one of the `k` anchors that lead.

## keep_confident_detections

Keeps each image's rows whose score exceeds the threshold, in their order; an equal score is
dropped. The rows per image are the row count over the batch, and a batch that does not divide them
is refused. Validation of a one-to-one head is `select_top_detections` followed by this filter at
`K_VALIDATION_CONFIDENCE`.
