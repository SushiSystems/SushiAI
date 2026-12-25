# tests/vision/datasets/test_compose_recipe/test_stage_promises.cpp

Each case builds a one-stage `compose` chain for a 64 by 64 output and gives it a 48 by 64 sample
of one bright rectangle on black, with its mask, its box and a polygon of points every 2 pixels.
The program replaces `operator new` to count the allocations of one thread while a case asks. A
ThreadSanitizer build keeps the `operator new` of the sanitizer's runtime.

## KeepsImageMaskBoxAndPolygonAligned

After `affine` with rotation, shear and perspective, `random_resized_crop`, `min_iou_crop`,
`object_centric_crop`, `vertical_flip`, `rot90`, `elastic` and `aspect_pad`, over eight samples: a
pixel inside the mask's object is bright and one inside its ground is dark, every polygon point lies
within a pixel of its box, and no object pixel of the mask lies 3 pixels outside the box. At least
one sample keeps the object.

## ChangesTheImageAndNoLabel

`random_erasing`, `coarse_dropout` and `grid_mask` leave the mask, box and polygon as they were over
eight samples and change the image in at least one.

## GivesTheSameSampleOnAnyThread

A second chain on a second thread gives the bytes and the coordinates of the first, for each
geometric and occlusion stage.

## GivesTheSamePixelsForTheSameDraw

Two chains of each photometric stage give the same bytes over four samples, at the size and channel
count of the input.

## AllocatesNothingInTheSteadyState

After one pass over sixteen samples, a second pass over the same samples allocates nothing with
`operator new`, for each photometric stage. Allocations of libjpeg through `malloc` are not counted.
A ThreadSanitizer build counts nothing and skips the case.
