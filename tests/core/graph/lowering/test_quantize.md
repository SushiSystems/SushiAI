# tests/core/graph/lowering/test_quantize.cpp

Suite: `Medium_FakeQuantizeLowering`.

The file compiles `K_FAKE_QUANTIZE`, its mask and its step term over twelve FLOAT32 values of a
`[3, 4]` tensor. The values hold ties, values past both ends of the grid and values inside it. The
expected numbers come from `std::nearbyint` on the host.

## ASymmetricGridEqualsTheHostReference

One scale of 1 and a range of -4 to 3. The value is `(clamp(round(x), -4, 3)) * s`, the mask is one
exactly where nothing was clamped, and the step term is `round(x/s) - x/s` inside the range and the
clamped bound outside it.

## AScalePerChannelEqualsTheHostReference

A range of 0 to 15 with a zero point of 8, first with one scale per row and then with one per
column.

## TheBuilderRefusesAScaleOrGridItCannotUse

A scale of three entries under a per-tensor grid is refused as `InvalidDescription`, and the
message names the `[1]` it wanted.
