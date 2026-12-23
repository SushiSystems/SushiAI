# Fine-tuning with adapters

A training file of version 7 can attach low-rank (LoRA or DoRA) adapters to the linear and
convolution layers of a model and train them alone. The base weights stay as `weights` supplies them, and
`sushiai export --merge-adapters` folds a trained run back into a plain weight file.

**Describes:** `modules/layers/train/include/SushiAI/train/adapter_rules.hpp`,
`applications/programs/source/adapter_merge.cpp`

## The block

```json
"weights": "base.sushi",
"adapters": {
    "type": "lora",
    "rank": 16,
    "alpha": 32,
    "rank_stabilized": true,
    "dropout": 0.05,
    "lora_plus_ratio": 4,
    "targets": ["*.qkv", "*.proj"]
},
"adapter_checkpoint": "tuned.adapter.sushi"
```

| Key | Default | Meaning |
| --- | --- | --- |
| `type` | required | The adapter: `lora`, or `dora`, which also trains a magnitude per output |
| `targets` | required | Whole-name `*` patterns of layers; each must name at least one |
| `rank` | 8 | The width of the low-rank path |
| `alpha` | the rank | The path is scaled by `alpha / rank` |
| `rank_stabilized` | false | Scales by `alpha / sqrt(rank)` instead (rsLoRA) |
| `dropout` | 0 | Drop rate of the path's input, training only |
| `lora_plus_ratio` | 1 | Multiplies the rate of every `lora_b` (LoRA+) |
| `adapter_checkpoint` | none | Top-level key: where the run writes the adapters alone |

A target matches a layer name, which is a parameter name without its last part:
`backbone.0.conv` for `backbone.0.conv.weight`. Grouped, depthwise and weight-standardised
convolutions take no adapter.

## What the run trains

Each layer a target names gets `lora_a`, shaped as its weight with `rank` outputs, and
`lora_b`, `[outputs, rank]`, which starts at zero, so the first step computes what the base
model computes. DoRA adds `dora_magnitude`, one number per output, which also starts at zero: it
is the change of that output's weight norm. Every other parameter is frozen and every batch
normalisation keeps its running statistics. `freeze` rules can still freeze an adapter. `lora_a`
and `lora_b` decay as weights do; `dora_magnitude` does not decay.

`checkpoint` and `averaged_weights` hold the base and the adapters together, so a run resumes
from them. `adapter_checkpoint` holds the parameters the run ends with, not the averaged ones.
`weights` may be a plain base file, which leaves the adapters at their first values.

## Merging

```bash
sa export --merge-adapters model.json run.sushi --training train.json -o merged.sushi
sa export --merge-adapters model.json base.sushi --training train.json \
    --adapter tuned.adapter.sushi -o merged.sushi
```

The first form takes a file that holds the adapters too, such as `checkpoint`; the second takes
the base weights and the adapter file. The merged file holds no adapter and `sushiai inference`
reads it with the plain model file.
