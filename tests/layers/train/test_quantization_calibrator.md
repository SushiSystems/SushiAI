# tests/layers/train/test_quantization_calibrator.cpp

Suite: `Medium_QuantizationCalibrator`, at 4 and 8 bits.

## TheCalibratedOutputIsWithinTheRoundingBound

A `6 -> 3` linear row with a fixed weight is calibrated on one synthetic batch with min and max,
so nothing clips. Each rounding is then off by at most half a step, so each output of the
quantised layer is within `sum(|w| s_x/2 + |x| s_w/2 + s_x s_w/4)` of `W x + b`, with `s_x` the
batch's largest input over `q_max` and `s_w` the output's largest weight over `q_max`.
