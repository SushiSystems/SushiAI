# modules/vision/detect/include/SushiAI/vision/detect/ground_truth.hpp

## GroundTruthRows, GroundTruthBatch

A batch's labels arrive as rows, one per object: the image it belongs to, its class and its box as
centre and size in fractions of the image. An assigner reads a rectangle, `[B, M]` with M the
largest object count of an image. `GroundTruthBatch` is that rectangle, with a flag per row that is
0 in the padding. `weights`, the optional loss weight of each image, is not a label:
`pad_ground_truth` leaves it empty.

## pad_ground_truth

Counts the rows of each image, sizes the rectangle and places every row in its image's next free
slot, so rows of one image keep their order and need not be adjacent in the input. The box becomes
corners in pixels. A row whose centre is the origin of the image is one a loader filled with zeros,
and it is placed with its flag at 0. Everything an earlier call left in the batch is replaced.

`InvalidDescription` comes back for a batch below 1, arrays of different row counts and an image
index outside the batch; nothing is written then.

## scale_boxes

Multiplies the x values of every box by one factor and the y values by another, for a batch whose
images were resized after padding.
