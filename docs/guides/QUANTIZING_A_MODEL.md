# Quantising a model

**Describes:** `modules/layers/nn/source/fake_quant_adapter.cpp`,
`modules/layers/train/source/quantization_calibrator.cpp`,
`applications/programs/source/quantization_setup.cpp`,
`applications/programs/source/quantize_run.cpp`

A `quantization` block in a training file states integer grids of 2 to 8 bits for a model's
weights and inputs. `sushiai train` trains on them, `sushiai quantize` fits them to weights that
are already trained. The model file stays as it is in both.

```json
{
  "sushiai_train": 7,
  "model": "model.json",
  "weights": "float.sushi",
  "objective": {"type": "cross_entropy"},
  "quantization": {"weight_bits": 8, "activation_bits": 8},
  "checkpoint": "quantised.sushi"
}
```

The data, the optimizer and the epochs are stated as in any training file.

| Key | Meaning | Unstated |
| --- | --- | --- |
| `weight_bits` | 2 to 8 | 8 |
| `activation_bits` | 2 to 8, or 0 to leave the inputs as floats | 8 |
| `per_channel` | one weight scale per output channel | true |
| `symmetric_activations` | false gives each input an unsigned grid with a fitted offset | true |
| `learn_scale` | train the scales with the learned step size gradient | false |
| `targets` | name patterns of the `linear` and `conv2d` layers to quantise | `["*"]` |
| `calibration` | `method` `minmax` or `percentile`, `percentile` in (50, 100], `batches` | `minmax`, 99.99, 8 |

A block states nothing for a layer it does not name. A layer that holds a LoRA or DoRA adapter
cannot also be quantised.

## Calibration

A run that starts from weights with no scales fits them before its first step, from the first
`calibration.batches` batches of the training data. `minmax` covers every value seen;
`percentile` leaves the largest outliers outside the grid, which helps when a few activations are
far above the rest. Each weight scale covers the largest weight of its output
channel, or of the whole tensor with `"per_channel": false`.

The checkpoint holds the scales beside the weights, so a resumed run reads them and does not fit
again.

## Quantising without training

```
sa quantize model.json float.sushi --training quantise.json --output quantised.sushi
sa inference model.json quantised.sushi eval.json --training quantise.json
```

`quantise.json` is a training file with a `quantization` block, and `{}` takes every default. The
command reads its `data`, passes the first `calibration.batches` batches through the float weights
and writes the fitted scales beside them. It trains nothing and replaces an existing output only
with `--force`.

A file that holds scales is loaded by a model that has them, so `inference` needs `--training` for
it. With the flag, weights and activations are rounded onto their grids, and weights without
fitted scales are refused.

## Exporting

```
sa export --merge-adapters model.json quantised.sushi --training quantise.json -o weights.sushi
```

The exported file has plain weights rounded onto their grids, and `sushiai inference` or
`SushiEngine` runs it like any other, without `--training`. The activation scales stay in
`quantised.sushi`: the exported model computes its activations in floating point, so its accuracy
can differ slightly from that of `sa inference --training` over `quantised.sushi`.
