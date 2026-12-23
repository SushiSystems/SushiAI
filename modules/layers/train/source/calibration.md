# modules/layers/train/source/calibration.cpp


`train/calibration.hpp` scores and calibrates a classifier of any domain.

The functions are host-side and take a held-out set as `[rows, classes]` float logits, row-major,
and one int32 label per row. They return a `Result`: `InvalidDescription` for an empty set, fewer
than two classes, a logit count that is not `rows * classes`, a logit that is not finite, a label
outside `[0, classes)` naming its row, and a temperature that is not positive and finite. A head of
one logit, such as a yes or no, passes the two logits `[0, z]`.

`mean_negative_log_likelihood(logits, labels, classes, T)` is the mean of minus the log-probability
of each label under `softmax(logits / T)`, in nats. Each row is evaluated as `ln(1 + e) + (best
logit - label logit) / T` with `e` the sum of `exp((z - best) / T)` over the other classes, so a
tail too small to move 1 still counts and nothing overflows.

`fit_temperature(logits, labels, classes)` returns the `T` that minimises that loss. It searches
`ln T` between `ln K_MIN_TEMPERATURE` (0.01) and `ln K_MAX_TEMPERATURE` (100) by golden section and
stops when the bracket is `K_TEMPERATURE_LOG_TOLERANCE` (1e-8) wide, returning the middle of it. The
loss is convex in `1 / T`, so it crosses its slope once along `ln T` and the search finds the
minimum. The search holds no random source, so a set gives one `T`. A set the logits predict right
on every row has no finite minimum and returns `K_MIN_TEMPERATURE` within the bracket; a set wrong on
every row returns `K_MAX_TEMPERATURE`. The loss is flat to the precision of a double within about
`sqrt(u)` of the minimum, so `T` is known to about 1e-7, not to the width of the bracket.

`brier_score(logits, labels, classes, T = 1)` is the mean over the rows of the squared distance
between `softmax(logits / T)` and the one-hot label, in `[0, 2]`.

`expected_calibration_error(logits, labels, classes, T = 1)` bins the rows by confidence, the largest
probability of `softmax(logits / T)`, into `K_CALIBRATION_BINS` (15) equal-width bins over `[0, 1]`.
A confidence `c` is in bin `min(floor(15 c), 14)`, so a confidence of exactly 1 is in the last bin
and one on a boundary is in the upper bin. A row is right when the first class of its largest logit
is its label. The error is the sum over the bins of the share of rows in the bin times the absolute
difference between its accuracy and its mean confidence; an empty bin adds nothing. A caller measures
the effect of scaling by passing the fitted `T` here.

`IO::annotate_checkpoint` stores a fitted `T` as `calibration.temperature` in a `.sushi` file;
`sushiai inference --calibrate` fits and stores one, and later runs apply it.
