# Transformer block options and language data

Companion to [README.md](README.md) (phases 8 to 16). Covers the options of the transformer block,
the training objective and the data formats.

Execution ruling (2026-12-19): the owner selected inline execution for phases 8 to 10 and
delegated block composition, dataset role schemas and boundaries to the engineer.

## Block options (`modules/language/blocks`), phases 8 and 11 to 13

`TransformerBlock` and `CausalSelfAttention` compose primitives of `modules/layers/nn`
([ADAPTATION](../ADAPTATION/MODERN_LAYERS_AND_INIT.md)) through attributes of a model-file row. A
block is never copied per model family, and a file without the new keys builds the block of
phase 2 byte for byte.

| Attribute | Options (default) | Behaviour | Phase |
| --- | --- | --- | --- |
| `norm` | `"layer_norm"` (default), `"rms_norm"` | The normalisation of `norm1` and `norm2`, with optional post-norm arms | 8 |
| `ffn` | `"gelu"` (default), `"swiglu"`, `"geglu"` | The classic feed-forward or `NN::GatedFeedForward` | 8 |
| `layer_scale`, `drop_path` | `0.0` (off) | `NN::LayerScale` and `NN::DropPath` around the residual branches | 8 |
| `kv_heads` | a divisor of `heads` (default `heads`) | `heads` is multi-head, a smaller count grouped-query, 1 multi-query; keys and values project to `kv_heads * head_dim` and repeat across query groups | 11 |
| `qk_norm` | `false` | `NN::RMSNorm` per head on queries and keys before rotation, which bounds the logits | 11 |
| `window_size` | `0` (all) or `W` | Keys outside `[t - W + 1, t]` are masked | 11 |
| `positions` | `"learned"`, `"rotary"`, `"yarn"` | Rotation through `NN::RotaryTurn`, with the YaRN frequency ramp and attention temperature (B-85) | 12 |
| `checkpoint` | `false` | Wraps `forward()` in a checkpoint segment ([GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)) | 13 |

With `kv_heads < heads` the incremental cache holds `[1, kv_heads, T, head_dim]`, and the query
heads repeat the key and value groups by views before the score product.

## Data and objective (`modules/language/datasets`, `modules/language/training`), phases 9, 10 and 14 to 16

| Unit | Module | Design and roles |
| --- | --- | --- |
| `PackedTokenDataset` (9) | `language/datasets` | Documents joined by end-of-text tokens into full `[T]` windows. Publishes `inputs`, `labels`, `document_ids` and `position_ids` that restart at each document. The attention mask is `keep(i, j) = (j <= i) && (doc_id[i] == doc_id[j])`, so no gradient crosses a document |
| `NextTokenObjective` options (10) | `language/training` | `ignore_index` (-100) gives a position weight 0 and takes it out of the divisor; an optional `token_weights` `[N, T]` role multiplies that weight; label smoothing adds $\epsilon$ times the mean of the negative log-probabilities on kept positions, with no `[N, T, V]` one-hot |
| `MaskedLMCollator` (14) | `language/datasets` | Masks 15 % of the tokens (80 % to the mask token, 10 % to a random one, 10 % kept) and labels the rest with `ignore_index`, for the decision model's pretraining |
| `InstructionDataset` (15) | `language/datasets` | JSON lines of prompt and response, or of turns, packed or padded to `[T]`; every prompt token carries `ignore_index`, so the gradient flows from the response alone |
| `CorpusAudit` (16) | `language/datasets` | Exact duplicates, MinHash near duplicates, overlap of the splits and token-length percentiles, before a run starts |

## Module placement

| Component | Owning module | Allowed includes | Forbidden includes |
| --- | --- | --- | --- |
| The block options | `language/blocks` | `config`, `failure`, `graph`, `nn`, `shape` (`dtype`, `seam` private) | `vision/*`, `layers/train`, `language/training`, `language/generation`, `language/text` |
| The datasets, collators and audit | `language/datasets` | `config`, `data`, `dtype`, `failure`, `shape`, `language/text` | `vision/*`, `layers/nn`, `layers/train`, `language/blocks`, `language/generation` |
| The objective options | `language/training` | `config`, `data`, `failure`, `graph`, `nn`, `train` | `language/generation`, `vision/*`, `layers/io` |

`fit_temperature` and `expected_calibration_error` live in `layers/train`, where
[ADAPTATION](../ADAPTATION/README.md) phase 3 moved them so vision and language share them;
`language/training` keeps deprecated names for them.
