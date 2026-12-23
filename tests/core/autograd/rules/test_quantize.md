# tests/core/autograd/rules/test_quantize.cpp

Suite: `Medium_FakeQuantizeGradient`.

The reference is the straight-through surrogate: the rounding offset `round(x/s) - x/s` is held at
its value at the probe point, so the surrogate is piecewise smooth and a central difference in
FLOAT64 gives its slope. The loss is `sum(c * fake_quantize(x, s))` over a `[2, 3]` tensor, and the
scale's expected gradient is multiplied by the grid's gradient scale of 0.25.

## PerTensorInsideAndOutsideTheRange

One scale of 0.5 over values inside, below and above a range of -4 to 3. The input gradient is
`c` where the grid does not clamp and zero where it does.

## PerChannelScalesSumTheirOwnEntries

One scale per row and then one per column. Each scale's gradient is the sum over its own entries
alone.
