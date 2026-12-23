# tests/core/graph/test_fake_quant_grid.cpp

Suite: `Small_FakeQuantGrid`.

## TheAttributesHoldTheGrid

A grid with a range of 0 to 15, a zero point of 7, one scale per last-axis index and a gradient
scale of 0.125 is written with `fake_quant_attributes` and read with `read_fake_quant_grid`. Every
member comes back unchanged.
