# modules/vision/detect/include/SushiAI/vision/detect/free/assigner_config.hpp

## AssignerConfig

The settings of a `TaskAlignedAssigner`. The metric of a pair is `score^alpha * overlap^beta`; the
member defaults, 13 candidates with `alpha` 1 and `beta` 6, are those of Feng et al., *TOOD* (ICCV
2021). `stride_val` is the smallest side the candidate test gives a box and `eps` keeps the
normalisation finite; `topk2` is the second selection, off while it equals `topk`.

## one_to_many_assigner_config, one_to_one_assigner_config

The two branches of a detector trained with dual assignments (Wang et al., *YOLOv10*, 2024). Both
use `alpha` 0.5 and `beta` 6.

| Branch | `topk` | `topk2` | Effect |
| --- | --- | --- | --- |
| one-to-many | 10 | 10 | up to ten anchors train each box |
| one-to-one | 7 | 1 | seven anchors are considered and one trains the box |

`stride_val` is the second stride of the model, its only one when there is one, and 16 for an empty
list. A class count below 1 stops the process.
