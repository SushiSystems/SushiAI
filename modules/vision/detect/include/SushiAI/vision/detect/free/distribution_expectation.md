# modules/vision/detect/include/SushiAI/vision/detect/free/distribution_expectation.hpp

## expect_distances

The host decode of a box output that is a distribution, for inference (Li et al., *Generalized Focal
Loss*, NeurIPS 2020). The head writes `reg_max` logits for each side of a box; channel
`side * reg_max + bin` holds bin `bin` of side `side`, sides in the order left, top, right, bottom.
The distance is the mean bin index under the softmax of the side's logits.

The softmax runs in double, shifted by the side's largest logit, and the mean is narrowed once. With
`reg_max = 1` there is no distribution and the output is copied. A logit that is NaN or infinite
returns `InvalidDescription`, naming its index, and writes no distance.

## fill_distribution_projection

Writes the `[reg_max, 1]` leaf, 0 to `reg_max - 1`, the graph form multiplies the probabilities by.
