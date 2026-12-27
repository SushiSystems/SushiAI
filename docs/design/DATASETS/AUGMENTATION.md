# Vision and sampling augmentation

Companion to [README.md](README.md) (phases 9 to 16). Covers composable vision augmentation,
dataset sampling policies and dataset hygiene checks.

Execution ruling (2026-12-19): the owner selected inline execution for these phases and
delegated transform interfaces, schema keys and module placement to the engineer.

## What the pipeline is for

The default pipeline is one fixed sequence: 4-image mosaic, translation and scale affine, HSV
jitter, horizontal flip. Classification and segmentation need random resized crops, colour and
policy augmentation and batch mixing. Detection of small and rare objects needs IoU-aware and
object-centred crops, Copy-Paste, Mosaic-9 and full warps. Field data needs blur, noise, CLAHE,
occlusion and JPEG artefacts, and imbalanced data needs class-aware sampling and several sources
in one run.

## Transform interfaces (phase 9)

`vision/imaging` splits a transform into three narrow interfaces, so a pixel transform never sees
a mask or a partner source.

| Interface | `apply` takes | May change |
| --- | --- | --- |
| `PixelTransform` | `Image&`, `Random&` | Bytes; never the size |
| `SpatialTransform` | `SampleCanvas&`, `Random&` | Pixels, size, boxes, polygons and mask together |
| `PartnerTransform` | `SampleCanvas&`, `PartnerContext`, `Random&` | The same, with other samples loaded through the context |

`SampleCanvas` holds the image, the labels, an optional aligned mask with its void value, the
original and loaded sizes and the copy number of a repeated sample. A spatial transform samples
pixels bilinearly and masks by nearest neighbour, warps polygon vertices and clips them to the
canvas, takes a box from the clipped polygon when there is one and from the four warped corners
otherwise, and drops a box under the area or aspect filters.

`TransformChain` runs an ordered list of stages, each behind a `StageGate`: probability, first
epoch, end epoch (exclusive) and closing epochs counted from the end of a run. Closing epochs are
the late cooldown that turns mosaic, Copy-Paste and policies off before the run ends; they apply
only when the run states its length through `begin_run`.

A chain draws in one of two stream policies:

- `Shared`: one generator per sample serves every stage in turn. The
  `default` preset uses it, because it draws as the transform functions do when they are called in sequence.
- `PerStage`: stage `k` draws from the sample's generator derived by `k`, so gating one stage off
  leaves the draws of the others alone. A composed pipeline uses it.

Each worker owns a chain and its scratch images, and a sample is a function of the seed, the epoch,
the sample index and the copy number, so the thread count does not change a batch.

### Recipes and the training file (B-80)

`Vision::Datasets::ChainRecipe` builds a chain for an output size. `transform_table()` holds one row
per stage type: its name, its keys, its default probability and its factory, registered by family,
so a new transform is a class and a row. `"pipeline"` in a data section takes three forms:

1. A name: `"none"`, `"default"` or `"darknet"`.
2. `{"preset": "default", ...}` with any of `close_mosaic`, `mosaic`, `scale`, `translate`,
   `degrees`, `shear`, `perspective`, `hsv_h`, `hsv_s`, `hsv_v`, `fliplr` and `flipud`.
3. `{"type": "compose", "stages": [...]}`, each stage with `"type"`, `"p"`, `"start_epoch"`,
   `"end_epoch"`, `"close_epochs"` and the keys of its row.

A recipe is built once at load against a check size, so a bad stage fails before any data is read.

## Transform catalog (phases 10 to 12 and 14)

Geometric and occlusion transforms (`vision/imaging`): full affine with perspective, random resized
crop with a bilinear, bicubic, area or drawn-per-image kernel, minimum-IoU crop, object-centric
crop, vertical flip, quarter turns, elastic, aspect pad, random erasing, coarse dropout and grid
mask.

Photometric and sensor transforms (`vision/imaging`): colour jitter, grayscale, sharpness, Gaussian
and motion blur, sensor noise, the tone curves (gamma, auto contrast, equalise, posterize,
solarize) and tile CLAHE.

`JpegCompressionTransform` lives in `vision/codecs`: `vision/codecs` depends on `vision/imaging`
and keeps libjpeg private, so placing it in `vision/imaging` would close a cycle and leak libjpeg.
Its error path goes through `seam`, a private dependency of codecs.

Partner transforms: `mosaic9` and detection `mixup` in `vision/imaging`; `copy_paste` in
`vision/datasets`, which already links `vision/segment` privately, so imaging never includes it.
Copy-Paste pastes partner objects that have polygons, updates pixels, mask, polygons and boxes, and
drops an object of the sample whose uncovered fraction falls under `min_visibility`. Detection MixUp merges both box lists
without per-box weights: the anchor objective takes no weight per box.

Policies:

| Policy | Where | Draws |
| --- | --- | --- |
| 3-Augment | `one_of_pixel` stage | One of grayscale, solarize, Gaussian blur |
| TrivialAugmentWide | `magnitude_policy` | One operation at a drawn strength |
| RandAugment | `magnitude_policy` | `ops` operations at `magnitude` |
| AugMix | `augmix`, with a `repeated` sampler and `augmix_jsd` | `width` chains blended with Dirichlet weights |

The AugMix consistency loss needs three views of one image in one batch. `repeated` sampling with
3 copies puts them side by side, `keep_first_copy` leaves the first clean, and
`Train::AugMixJsdObjective` reads the rows in triples: cross-entropy on the clean view plus
`lambda` times the Jensen-Shannon divergence of the three predictions. No second dataset class is
needed. AugMix refuses samples with boxes or masks.

## Batch transforms (phase 12)

`Data::BatchTransform` reads a source batch and writes a separate output batch, which it first
describes, so it can add a role and can run beneath the threaded loader without aliasing.
`TransformedDataset` wraps a dataset with one. MixUp and CutMix pair row `i` with row `n - 1 - i`,
take one `beta(alpha, alpha)` weight per batch drawn from (seed, epoch, batch index) and publish
float32 `soft_labels` beside int32 `labels`, so metrics keep hard labels. `SwitchTransform` picks
one of any two transforms per batch and requires both to publish the same targets.

A role that changes the loss, `soft_labels` or `sample_weight`, must be accepted by the objective:
`match_roles` refuses data that publishes one an objective would silently ignore. The detection
program refuses both.

## Sampling and data quality (phases 13, 15 and 16)

- **Samplers.** An `IndexSampler` maps (epoch, position) to a sample and a copy number, a pure
  function of the seed. `WeightedSampler` uses systematic sampling over cumulative expected counts,
  so each sample's count differs from its expectation by less than one and no alias table or draw
  with replacement is needed. Repeat factor sampling (LVIS) is a weighted sampler whose weight is
  `max(1, sqrt(t / f_c))` over an image's categories and whose epoch is as long as their sum. `RepeatedSampler` keeps the epoch's length and
  gives each copy its own augmentation draw.
- **Mixtures.** `MixtureDataset` picks one source per batch in proportion to its weight times its
  size to the power `alpha`, and requires every source to publish the same input and targets.
- **Sample weights.** A dataset publishes float32 `[N]` `sample_weight` when a weights file or a
  CSV column states one, or a mixture source states a scale. The objectives that read an output
  selection apply it as `(1/N) Σ wᵢ ℓᵢ`. Every split such an objective reads must publish the role.
  Rings and the language datasets read no weights of their own; only a mixture source's scale
  publishes the role for them.
- **Audit.** `sushiai audit <train.json>` runs on the host. `Data::audit_dataset` reads every batch
  for non-finite values, class indices out of range, class skew and channel statistics;
  `find_shared_files` compares the digests of two splits; `audit_vision_split` opens every listed
  file for missing and undecodable images and masks and degenerate boxes. A `DatasetEntry` may
  carry a `DatasetFileAuditor`, so the program audits files without naming vision. A label file a
  reader refuses makes its split one `unreadable split` fault.
- **Multi-scale batches.** A training file states `"multi_scale": {"sizes": [[h, w], ...],
  "every": n}`. Each block of n batches draws one size from the run's seed, so a resumed run
  restores the batch count of each size from the schedule alone. A detection run traces one graph
  per size at its start, binds them to one set of parameters and gradients and sums every batch
  into one `Train::UpdatePlan`, so one accumulation may span two sizes. The host resizes the images
  bilinearly and scales their boxes. Every size is compiled up front, not on first use, so a size
  the model cannot trace fails before the first batch.

## Not implemented

| Item | Phase | What it needs |
| --- | --- | --- |
| Multi-scale batches of a classifier, a segmenter or a cluster run | none | Their runs record one step; the file is refused with the key |
| FixRes | none | A second run at the test size over the first run's weights; no run has shown one |
| Multi-crop | none | A self-supervised objective that reads the crops; none exists |

Mixing on device tensors is outside these phases: the host transforms run beneath the loader, and
no run has shown the loader starving a step.

## Module placement

| Component | Module | Must not include |
| --- | --- | --- |
| The three interfaces, `TransformChain`, geometric, photometric and policy transforms | `vision/imaging` | `vision/codecs`, `vision/segment`, `core/data`, `layers/*`, `language/*`, JPEG or PNG headers |
| `JpegCompressionTransform` | `vision/codecs` | `vision/datasets`, `vision/segment`; `<jpeglib.h>` in a header |
| `ChainRecipe`, `transform_table`, `CopyPasteTransform`, `WeightedCollator`, the vision audit | `vision/datasets` | `layers/nn`, `layers/train`, `vision/training`, `language/*` |
| Samplers, `BatchTransform`, mixing, `MixtureDataset`, the audit | `core/data` | `layers/*`, `vision/*`, `language/*` |
| `AugMixJsdObjective` | `layers/train` | `vision/*`, `language/*` |
| `UpdatePlan`, the shared update of several steps | `layers/train` | `vision/*`, `language/*` |
| The `multi_scale` section and its draw | `vision/training` | `vision/datasets`, `applications/*` |
| `MultiScaleFamily`, which resizes each batch and picks its step | `applications/programs` | |

## Literature and references

- Yun et al. (2019), *CutMix*; Zhang et al. (2018), *mixup*; Bochkovskiy et al. (2020), *YOLOv4*
  (Mosaic).
- Ghiasi et al. (2021), *Simple Copy-Paste is a Strong Data Augmentation Method for Instance
  Segmentation*.
- Müller and Hutter (2021), *TrivialAugment*; Cubuk et al. (2020), *RandAugment*; Hendrycks et al.
  (2020), *AugMix*.
- Touvron et al. (2019), *Fixing the train-test resolution discrepancy*; Hoffer et al. (2020),
  *Augment your batch*.
- Gupta et al. (2019), *LVIS* (repeat factor sampling); Liu et al. (2016), *SSD* (IoU crop).
