# modules/vision/detect/include/SushiAI/vision/detect/free/distribution_targets.hpp

## fill_distribution_weights

The leaf the distribution focal loss (Li et al., *Generalized Focal Loss*, NeurIPS 2020) multiplies
`log_softmax` by, so the loss is `-sum(log_softmax(bins) * weights)` with no gather. A target `t`
lies between two bins and is spread over them by nearness:

| Step | Value |
| --- | --- |
| clamp | `t` into `[0, reg_max - 1 - K_DISTRIBUTION_MARGIN]`, so the bin above exists |
| bins | `b = floor(t)` and `b + 1` |
| weights | `1 - (t - b)` and `t - b` |
| scale | both times `normalized_weight / 4`, the mean over the four sides |

A background row has `normalized_weight` 0, so all its bins are 0. The gain is the caller's. A target
distance or a weight that is NaN or infinite returns `InvalidDescription` before anything is
written, since the clamp would pass a NaN to the bin index.
