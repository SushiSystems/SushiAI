# tests/vision/imaging/test_reference_order.cpp

Suites: `Small_ReferenceOrder`.

Each stage is a double that writes its name into a journal; the chain runs once over an empty
canvas.

## TheStagesRunInTheReferenceOrder

`add_reference_stages` orders the stages mosaic, affine, colour, vertical flip, flip.

## ANullVerticalFlipLeavesTheStageOut

With no vertical flip the chain holds four stages and runs the other four in the same order.
