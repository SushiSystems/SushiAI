# Adapters, quality objectives, distillation and quantisation

Detail page for [ADAPTATION](README.md) phases 6 to 14. Covers LoRA and DoRA adapters and weight
merging, the regularisation and noisy-label objectives, contrastive and distillation training,
quantisation and structured pruning.

## 1. Parameter-efficient fine-tuning (`modules/layers/nn`, `modules/layers/io`)

### Adapter decorators

`NN::LoraAdapter` and `NN::DoraAdapter` attach to a frozen `Linear` or `Conv2d`, which keeps its
parameter names, so pretrained `.sushi` weights load without a rename map, and add the trainable
`lora_a` and `lora_b` beside them:

- **LoRA** (Hu et al., 2021): $y = W_0 x + s \cdot B(A(\mathrm{dropout}(x)))$, with
  $A \in \mathbb{R}^{r \times d_{\text{in}}}$ drawn Kaiming uniform,
  $B \in \mathbb{R}^{d_{\text{out}} \times r}$ starting at zero so step 0 equals the base model
  bit for bit, and $s = \alpha / r$.
- **rsLoRA** (`"rank_stabilized": true`; Kalajdzievski, 2023): $s = \alpha / \sqrt{r}$, which keeps
  gradients in range at ranks of 32 and above.
- **LoRA+** (Hayou et al., 2024): `lora_b` joins a `ParameterGroup` with `lr_scale` of the stated
  ratio (4 to 16) through `Train::ParameterGroupAssigner`
  ([TRAINING_ENGINE](../TRAINING_ENGINE/OPTIMIZERS_AND_SCHEDULES.md)).
- **DoRA** (`"type": "dora"`; Liu et al., 2024): $W' = m \cdot (W_0 + s B A) /
  \|W_0 + s B A\|_c$ with a trainable magnitude $m \in \mathbb{R}^{d_{\text{out}}}$. The
  parameter is $d$ in $m = \|W_0\|_c + d$, zero at the start: the gradient of $d$ is that of $m$,
  the first step equals the base model bit for bit, and no step has to read the loaded weights to
  initialise it. The norm is differentiated exactly; the paper's detached norm, a memory
  saving, is not used. A row of zero norm is floored at $10^{-6}$. The adapter holds a
  `LoraAdapter` for the pair.

### Attachment and merging

The training file attaches adapters, so the model file does not change:

```json
"adapters": {
  "type": "dora",
  "rank": 16,
  "alpha": 32.0,
  "rank_stabilized": true,
  "dropout": 0.05,
  "lora_plus_ratio": 4.0,
  "targets": ["*.qkv", "*.proj", "*.expand"]
}
```
Source: not compiled

- **Placement:** the adapter sits in an `NN::AdapterSlot` inside `Linear` and `Conv2d` instead of
  a wrapper type, so layers inside vision and language blocks take one; a wrapper would have
  replaced a block's member types. `NN::WeightAdapter` is the interface a new kind implements.
- **Adapter-only checkpoints:** `IO::save_adapter_checkpoint` writes the trainable adapter tensors
  alone.
- **Merge:** `sushiai export --merge-adapters` runs `IO::merge_adapters`, which folds
  $W_0 + s B A$ (or DoRA's rescaled $W'$) into plain `Linear` and `Conv2d` records, so
  `sushiai inference` and `SushiEngine` run the result with no adapter cost.

## 2. Quality objectives (`modules/layers/train`)

Every objective implements `Train::Objective`, registers in `Train::register_objectives()`,
composes inside `SumObjective` and `ScheduledSumObjective` (which ramps term weights over epochs
through step scalars, as a two-head detection schedule needs), reads an optional `sample_weight`
(`[N]` float32) and optional `class_weights` (`[C]` float32), and passes `Autograd::gradcheck`.

`class_weights` is a key of the objective section, one value per class, and it multiplies its
class's term without changing the reduction. A new per-class loss is a `Train::ClassTerms`
implementation in a `Train::ClassLossObjective`; its targets are a `Train::ClassTargets`. A focal
objective states `mode` `multiclass` (softmax) or `multilabel` (sigmoid; a binary head is one
column). `logit_adjusted_ce` reads `class_counts` of the training split, which `sushiai audit`
prints. Varifocal reads the `quality_targets` role.

`cosine_margin` is a `ClassTerms` over the cosines of an `NN::CosineLinear` head, so the
prototypes are model weights. `ohem` wraps any `Train::RowLossSource`, a sample or a pixel loss,
and finds the threshold by bisection in the graph, since the graph has no sort.
`scheduled_sum` is a `SumObjective` whose `TermWeights` ramp between two epochs through [1]
leaves; a loop states the epoch with `begin_objective_epoch`.

| Objective | JSON `type` | Formulation and use |
| --- | --- | --- |
| Label smoothing and soft targets | `"cross_entropy"` | `label_smoothing` $\epsilon$ gives $\tilde{y} = (1-\epsilon) y + \epsilon / C$; accepts integer `labels` `[N]` or float `soft_labels` `[N, C]` from MixUp and CutMix |
| Soft-target binary cross-entropy | `"soft_bce"` | Sigmoid cross-entropy per class against soft targets, so blended classes are not treated as exclusive |
| Focal loss | `"focal"` | $-\alpha_t (1 - p_t)^\gamma \log p_t$ over binary, multi-label or multi-class logits |
| Varifocal loss | `"varifocal"` | Quality-weighted focal loss reading a `quality_targets` role in `[0, 1]`; `layers/train` includes no detection unit, and `vision/training` supplies the IoU target |
| Logit-adjusted cross-entropy | `"logit_adjusted_ce"` | Adds $\tau \log \pi_c$ from class priors computed once over the split, for long-tailed data |
| Noise-tolerant losses | `"symmetric_ce"`, `"generalized_ce"` | Symmetric cross-entropy with a clamped $\log q$, and $(1 - p_y^q) / q$, for mislabelled rows |
| Cosine margin | `"cosine_margin"` | Unit-norm embeddings and prototypes with an angular (ArcFace) or additive (CosFace) margin, for retrieval and open-set recognition |
| Hard example mining | `"ohem"` | Wraps a per-sample or per-pixel loss, keeps the hardest fraction through `K_LESS_EQUAL` and `K_SELECT` with no gradient through the mask |
| Contrastive | `"infonce"`, `"siglip"` | Normalised similarity matrix; symmetric cross-entropy for InfoNCE, pairwise sigmoid with a learnable bias for SigLIP, which works at small batch sizes |
| Distillation | `"distillation"` | Logit divergence (forward KL, reverse KL, generalised Jensen-Shannon) over a frozen teacher, a `teacher_logits` role or a live one; feature distillation on named ports with an optional projection; an EMA teacher fed weak views while the student reads strong ones |

The temperature and SigLIP's bias are model weights: a `logit_scale` row publishes them as
columns, as `cosine_margin` reads the prototypes of a head, so they are saved, trained and
exported with the model. A single tower learns from two views of each sample with
`"positives": "adjacent"`.

A teacher is a data decorator: `TeacherDataset` runs it on every batch and adds its outputs as
roles, so every objective reads a teacher as it reads data and no step knows of a teacher. Feature
distillation is `mean_squared_error` over such a role, with the projection a `linear` row of the
student. The EMA teacher is the student's graph run under `WeightEMA`'s averages
(`with_evaluation_weights`, which nests), and weak and strong views are the `teacher_view` batch
transform.

The detection and segmentation mechanisms built on these (`FocalTverskyObjective`,
small-target-aware assignment, progressive loss balancing, the matchability-aware loss) are
[VISION](../VISION/BACKBONES_AND_QUALITY.md) phases 7 and 8.

## 3. Quantisation and pruning

### Quantisation-aware training

Built on `K_FAKE_QUANTIZE`
([GRAPH_CAPABILITIES](../GRAPH_CAPABILITIES/TRAINING_GRAPH_SCALING.md)):

- A `quantization` block of a training file attaches an `NN::FakeQuantAdapter` to the `Linear`
  and `Conv2d` layers its `targets` name, in the `NN::AdapterSlot` a LoRA pair would use, so a
  layer holds one of the two, and layers inside blocks take it like any adapter. The adapter's
  result replaces the layer's own, so the float product is not computed.
- Weights and inputs sit on uniform grids of 2 to 8 bits,
  $\hat{v} = s \cdot (\mathrm{clamp}(\mathrm{round}(v / s) + z, q_{\min}, q_{\max}) - z)$,
  per tensor or per output channel, behind one `FakeQuantOptions`. `activation_bits` 0 leaves
  inputs as floats. An asymmetric input grid is unsigned and moves its offset
  $s \cdot \mathrm{round}(\mathrm{lo} / s)$, kept as state, out before rounding and back after.
- `weight_scale`, `activation_scale` and `activation_offset` are entries of the layer's state, so
  they are saved with the weights. They are constant unless `"learn_scale": true`, which trains
  them with the gradient of Esser et al. (2020), scaled by $1 / \sqrt{n q_{\max}}$.
- A finite difference of a rounding is zero almost everywhere, so the gradient check compares
  against the float layer's gradient at the rounded values, which the straight-through estimate
  equals where nothing clamps.

```json
"quantization": {
  "weight_bits": 8,
  "activation_bits": 8,
  "per_channel": true,
  "symmetric_activations": true,
  "learn_scale": false,
  "targets": ["*"],
  "calibration": {"method": "percentile", "percentile": 99.99, "batches": 8}
}
```
Source: not compiled

### Calibration (`Train::QuantizationCalibrator`)

A run whose scales are all zero fits them before its first step, on any run that states a
`quantization` block. The calibrator compiles an evaluation graph that publishes the input of
each quantised layer, counts `calibration.batches` batches of the training data into one
`Train::ValueHistogram` per port and writes the scales from the largest magnitude (`minmax`) or
the stated percentile. A weight scale covers the largest weight of its output channel. A
checkpoint that holds scales is not fitted again.

### Post-training quantisation (`sushiai quantize`)

The same calibrator runs on trained float weights, with no optimizer, objective or training graph:
the program builds the model, the data and the adapters of the `quantization` block, always fits
every scale and writes weights and scales to one checkpoint. `sushiai inference --training` attaches
the adapters before the model is traced and refuses a zero scale
(`Train::check_quantization_fitted`), so a forgotten calibration cannot run as a rounding by zero.
Every load draws the state of a model with adapters first (`Apps::draw_omitted_entries`), because a
weight file may leave the scales out and they must then hold the 0 they declare.

### Export

`sushiai export --merge-adapters` writes each quantised weight rounded onto its grid into plain
records. The activation scales stay in the checkpoint that holds them: `sushiai inference` runs the
exported weights with float activations, and `--training` over the checkpoint rounds them too.

### Structured pruning (`sushiai prune`)

Drops whole output channels of `linear` and ungrouped `conv2d` rows whose readers form a chain of
channel keeping rows ending in one `linear` or `conv2d` row (`find_channel_groups`). Channels rank
by weight norm, or by Taylor importance ($|\sum w \cdot \nabla w|$) over batches of a training
file fed through `feed_batch`, the path a training step feeds. A stated sparsity is dropped in one
run or in stages of the cubic schedule of Zhu and Gupta (2018); the program writes a model file
with the narrower widths and the kept slices, and the model recovers its accuracy under
`DistillationObjective` with the unpruned model as teacher. A row two rows read, a published row
and a row read through a channel mixing row keep their width. Attention heads are not pruned: the
attention rows state the head width as `dim / heads`, so dropping a head would change `dim`.
