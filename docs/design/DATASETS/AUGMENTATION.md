# Vision, tabular, and sampling augmentation

Companion to [README.md](README.md) (phases 9 to 17). Covers composable vision augmentation,
dataset sampling policies, tabular augmentation, and dataset hygiene checks.

Execution ruling (2026-12-19): the owner selected inline execution for these phases and
delegated transform interfaces, schema keys, and module placement to the engineer. The split into
phases 9 to 17 and the withdrawal of `Data::LoaderCursor` are the README's addition of 2026-12-20.

## Why the current pipeline hits a ceiling

`Vision::Imaging::TrainingPipeline` (`modules/vision/imaging/include/SushiAI/vision/imaging/pipeline.hpp`)
hard-codes one fixed sequence: load, 4-image mosaic, translation/scale affine, HSV jitter, and
horizontal flip. `modules/vision/datasets/source/pipeline_table.cpp` exposes only preset names
(`default`, `fit`, `darknet`), with no per-key overrides (backlog B-80) and no way to compose
arbitrary transforms.

What that blocks for training quality:

- Classification and segmentation models lack `RandomResizedCrop`, `ColorJitter`, `TrivialAugmentWide`,
  `RandAugment`, `AugMix`, `MixUp`, `CutMix`, and `Multi-Crop`.
- Small-object and rare-class detection models lack `MinIoURandomCrop`, `ObjectCentricCrop`,
  `Copy-Paste`, `Mosaic-9`, full rotation/shear/perspective warps, and `Multi-Scale` / `FixRes`
  resolution schedules.
- Real-world sensor tolerance lacks blur, sensor noise, `CLAHE`, `RandomErasing`,
  and in-memory JPEG re-encoding.
- Imbalanced datasets lack class-balanced sampling (`WeightedSampler`, `RepeatFactorSampler`) and
  multi-source mixtures (`MixtureDataset`), and tabular tasks lack feature-space augmentation.
- Silent data defects (corrupt headers, NaN labels, degenerate boxes, duplicate train/val files)
  can waste full runs before any error surfaces.

## Three-stage ISP transform architecture (Phase 9)

Rather than one wide virtual interface that forces pixel transforms to know about masks or partner
sources, `modules/vision/imaging` splits transforms into three narrow interfaces plus one
batch-level seam in `modules/core/data`.

```cpp
namespace SushiAI::Vision::Imaging
{
    /** @brief Holds mutable image, vector labels, and optional aligned mask for one sample. */
    struct SampleCanvas
    {
        Image image;
        Labels labels;
        Image* mask = nullptr;
        std::uint8_t mask_void_value = 255;
        ImageSize original_size{};
        ImageSize loaded_size{};
    };

    /** @brief Applies a pixel-only transform that preserves image dimensions and geometry. */
    class PixelTransform
    {
        public:
            virtual ~PixelTransform() = default;
            [[nodiscard]] virtual Status apply(Image& image, Random& rng) noexcept = 0;
    };

    /** @brief Applies a geometric transform to pixels, boxes, polygons, and optional mask together. */
    class SpatialTransform
    {
        public:
            virtual ~SpatialTransform() = default;
            [[nodiscard]] virtual Status apply(SampleCanvas& canvas, Random& rng) noexcept = 0;
    };

    /** @brief Combines the primary sample with partner samples drawn from a PartnerSource. */
    class PartnerTransform
    {
        public:
            virtual ~PartnerTransform() = default;
            [[nodiscard]] virtual Status apply(SampleCanvas& canvas,
                                               const SampleSource& samples,
                                               const MaskSource* masks,
                                               PartnerSource& partners,
                                               Random& rng) noexcept = 0;
    };
}
```
*Source: not compiled*

### Determinism, threading, and curriculum gating

- `TransformChain` stores an ordered vector of stages. Each stage carries a `StageKind`, a
  `probability` in `[0, 1]`, an optional `start_epoch`, and an optional `end_epoch` (exclusive,
  matching `is_mosaic_closed`). This directly supports **late-epoch augmentation cooldown**:
  turning off heavy transforms (Mosaic, Copy-Paste, MixUp, CutMix, RandAugment) in the final 10 to
  15% of epochs so BatchNorm statistics and class boundaries sharpen on clean inputs.
- Before running stage `k` on sample `index` in `epoch`, `TransformChain` derives an independent
  generator: `Random stage_rng = make_sample_random(seed, epoch, index).derive(k)`. Skipping or
  disabling stage `k` (via epoch gating or probability) cannot shift the draws of stage `k + 1`.
- Each worker thread in `Data::ThreadedLoader` owns one `TransformChain` instance with reusable
  scratch `Image` buffers, preserving zero steady-state heap allocations per sample and bit-for-bit
  thread-count invariance (1 worker vs 4 workers).
- Every `SpatialTransform` transforms RGB pixels with bilinear interpolation, optional `mask` with
  nearest-neighbour interpolation (filling uncovered pixels with `mask_void_value`), polygons by
  exact vertex warp plus Sutherland-Hodgman canvas clipping, and boxes from warped polygon hulls
  when polygons exist or from the four warped box corners otherwise, dropping boxes that fail
  minimum area or aspect-ratio filters.
- `TrainingPipeline` stays as a zero-overhead facade over `TransformChain` configured with
  `mosaic -> affine -> hsv -> hflip`. Acceptance requires bit-for-bit parity with existing tests.

### Registry and JSON schema (B-80)

`Vision::Datasets::TransformRegistry` maps stage type strings to config parsers and factory
functions. `data.pipeline` accepts three forms in `train.json`:

1. A string preset (`"default"`, `"fit"`, `"darknet"`), unchanged for backwards compatibility.
2. An object naming `"preset": "default"` plus individual key overrides (`close_mosaic`, `mosaic`,
   `scale`, `translate`, `degrees`, `shear`, `perspective`, `hsv_h`, `hsv_s`, `hsv_v`, `fliplr`,
   `flipud`), closing B-80 without breaking existing training files.
3. An object with `"type": "compose"` and an explicit `"stages"` array of stage descriptors, each
   with `"type"`, optional `"p"`, optional `"start_epoch"`, optional `"end_epoch"`, and stage-specific
   parameters.

## Vision transform catalog (phases 10 to 12 and 14)

### Phase 10: Geometric and occlusion transforms (`modules/vision/imaging`)

| Transform | Interface | Behaviour and label rules |
| --- | --- | --- |
| `FullAffineTransform` | `SpatialTransform` | Rotation (`degrees`), scale, translation, X/Y shear, and projective `perspective` homography (3x3 inverse warp). Recomputes boxes from clipped polygons when available so rotated boxes do not inflate unnecessarily. |
| `RandomResizedCropTransform` | `SpatialTransform` | Samples crop area fraction `[scale_min, scale_max]` and log-uniform aspect ratio `[ratio_min, ratio_max]` (up to 10 attempts, centre-crop fallback), resizes to target `ImageSize`. Supports **random interpolation mode** (`"interpolation": "random"` sampling `bilinear`, `bicubic`, or `area` per image, matching `timm` so models do not overfit to one resampling kernel). |
| `MinIoURandomCropTransform` | `SpatialTransform` | SSD/YOLO small-object crop: samples a target minimum IoU threshold from `{0.0, 0.1, 0.3, 0.5, 0.7, 0.9}` and keeps a crop only when every retained box meets the threshold and has its centre inside the crop. Prevents tiny objects from being wiped out by naive random crops. |
| `ObjectCentricCropTransform` | `SpatialTransform` | Samples a box from `canvas.labels` (optionally weighted toward rare classes) and centres a jittered crop around it. Essential for high-resolution imagery with sparse small targets. |
| `VerticalFlipTransform` | `SpatialTransform` | Vertical mirror (`y' = H - 1 - y`) for pixels, masks, boxes, and polygons. |
| `Rot90Transform` | `SpatialTransform` | Exact 0/90/180/270-degree rotation for isotropic domains (satellite, microscopy, medical). |
| `ElasticTransform` | `SpatialTransform` | Smooth Gaussian-filtered 2D displacement field (`alpha`, `sigma`) evaluated by bilinear lookup on images, nearest lookup on masks, and forward displacement on polygon vertices. |
| `AspectPadTransform` | `SpatialTransform` | Deterministic or randomly positioned letterbox padding to target aspect ratio with constant or edge-replicated border fill. |
| `RandomErasingTransform` | `PixelTransform` | Erases a random rectangle (area fraction, aspect ratio) using constant fill, per-channel mean, or uniform random noise. Also supports `CoarseDropout` (multiple small holes) and `GridMask` (regular lattice occlusion). |

### Phase 11: Photometric and sensor transforms

All photometric transforms below live in `modules/vision/imaging` as `PixelTransform`s, with one
intentional exception for JPEG compression to avoid a circular dependency.

| Transform | Module | Behaviour |
| --- | --- | --- |
| `ColorJitterTransform` | `vision/imaging` | Independent brightness, contrast, saturation, and hue adjustments in random channel-safe order, clamped to `[0, 255]`. |
| `GaussianBlurTransform` | `vision/imaging` | Separable horizontal + vertical Gaussian kernel with random `sigma` in `[sigma_min, sigma_max]`. |
| `MotionBlurTransform` | `vision/imaging` | Linear directional kernel at random angle and odd kernel length `k`. |
| `SensorNoiseTransform` | `vision/imaging` | Additive Gaussian read noise, signal-dependent Poisson/shot approximation, and salt-and-pepper impulse noise. |
| `ToneTransform` | `vision/imaging` | Random gamma curve, tile-based CLAHE (local histogram equalization with clip limit), `AutoContrast`, `Equalize`, `Posterize`, `Solarize`, `Sharpness`, and `RandomGrayscale`. |
| `JpegCompressionTransform` | `vision/codecs` | In-memory libjpeg-turbo encode + decode at random quality `[q_min, q_max]` using pre-allocated memory buffers (`jpeg_mem_dest` / `jpeg_mem_src`). Lives in `vision/codecs` because `vision/codecs` depends on `vision/imaging` and links `JPEG::JPEG` privately; placing it in `vision/imaging` would create a cycle and leak libjpeg. |

### Phases 12 and 14: partner transforms, batch transforms, and policies

| Feature | Module | Design and invariants |
| --- | --- | --- |
| `Mosaic9Transform` | `vision/imaging` | `PartnerTransform` placing 9 samples on a 3x3 canvas before cropping to `image_size`, sharing the canvas/label clipping helpers of `mosaic.cpp`. |
| `CopyPasteTransform` | `vision/datasets` | `PartnerTransform` that copies segmented foreground objects from a partner sample onto the primary canvas, updating image pixels, semantic mask, polygons, and boxes (dropping heavily occluded source boxes below a visibility threshold). Lives in `vision/datasets` (which already depends on `vision/imaging` publicly and `vision/segment` privately, beside `polygon_mask.cpp`) so `vision/imaging` never includes `vision/segment`. |
| `BatchTransform` seam (host + optional GPU lane) | `core/data` | `class BatchTransform { virtual Status apply(Batch& batch, std::uint64_t seed, std::int32_t epoch, std::size_t batch_index) noexcept = 0; };`. Runs after collation inside `ThreadedLoader` or a wrapping `TransformedDataset` on already-collated `[N, ...]` tensors. Supports both CPU host buffers and an optional **device-resident lane** (Kornia / Keras preprocessing pattern) executing `MixUp`, `CutMix`, channel normalization, and batch `RandomErasing` directly on `SushiBLAS::Tensor` buffers when CPU worker threads saturate. |
| `MixUpTransform`, `CutMixTransform`, and `MixUpCutMixSwitch` | `core/data` | Concrete `BatchTransform`s operating on `[N, ...]` inputs and `labels` (emitting soft `[N, C]` float targets when labels are integer classes, or blending existing float targets). `MixUpCutMixSwitch` alternates MixUp ($\alpha = 0.8$) and CutMix ($\alpha = 1.0$) with configurable `switch_prob` (default `0.5`, matching `timm` / DeiT-III). Works for both vision batches and tabular 1D batches (`MixUp-1D`). Pairwise `beta(alpha, alpha)` weights are drawn deterministically from `(seed, epoch, batch_index)`. For detection batches, `MixUp` merges box/class lists up to `max_boxes` with per-box mix weights (`vision/datasets` variant). |
| `ThreeAugment` (`3-Augment`; DeiT-III / `timm`) | `vision/imaging` | Uniformly samples exactly one of `{RandomGrayscale, Solarize, GaussianBlur}` per sample before color jitter and flip. Matches or beats heavier search policies on ViTs with zero hyperparameters. |
| `TrivialAugmentWide` | `vision/imaging` | Parameter-free policy: picks one operation uniformly from a configurable pool of `PixelTransform`/`SpatialTransform` ops and draws one uniform strength bin `[0, 30]`. Strong baseline with zero tuning. |
| `RandAugment` | `vision/imaging` | Samples `N` operations with replacement at shared magnitude `M`. |
| `AugMix` | `vision/datasets` + `layers/train` | Blends `k` random augmentation chains with Dirichlet weights plus original image. When paired with JSD consistency training, `AugMixDataset` emits roles `inputs`, `aug1`, `aug2` and `Train::AugMixJSDObjective` adds `lambda * JSD(p_clean, p_aug1, p_aug2)` via `SumObjective`. |
| `MultiCropTransform` | `vision/datasets` | Produces `2` global crops (`224x224`, large scale) and `M` local crops (`96x96`, small scale) as named batch roles for DINO/SwAV-style self-supervised pretraining. |
| `MultiScaleSchedule` and `FixRes` | `vision/datasets` + `layers/train` | Per-epoch or per-N-step target `ImageSize` schedule (snapped to model stride, e.g. multiples of 32) plus late-epoch resolution upscale (`FixRes`) where training switches from strong crop jitter to validation-matched resolution and lighter augmentation to close the train-test scale discrepancy. Requires a compiled step cache keyed by input `ImageSize` in `Trainer` (reusing the same `ModelState` parameters). |
| `RepeatedAugmentation` | `core/data` | `RepeatedSamplePolicy` repeats each sample index `K` times (default `K = 3`) inside one epoch's permutation while passing distinct repetition indices into `make_sample_random(seed, epoch, slot_index)`, giving every copy an independent augmentation draw within the same batch or adjacent batches. |

## Data quality, sampling, and tabular augmentation (phases 13 and 15 to 17)

Real-world model accuracy frequently depends more on sampling balance and dataset cleanliness than
on optimizer tweaks. Phases 13 and 15 to 17 add four task-agnostic components in `core/data` (plus a dataset
audit helper in `vision/datasets` for image/box checks):

1. **`Data::MixtureDataset` (`core/data`)**: Combines multiple `Dataset` instances with explicit
   sampling weights (static or temperature-scaled by size $p_i \propto |D_i|^\alpha$, where
   $\alpha \in [0, 1]$ balances large and small sources), verifying that every child publishes
   identical `targets()` roles and `sample_dtype()`.
2. **`Data::WeightedSampler` and `Data::RepeatFactorSampler` (`core/data`)**: Deterministic
   epoch-aware index samplers using alias tables seeded by `(seed, epoch)`:
   - `WeightedSampler`: inverse-frequency or user-provided per-sample weights for imbalanced
     classification and regression.
   - `RepeatFactorSampler` (LVIS / Gupta et al.): computes per-category repeat factor
     $r_c = \max(1, \sqrt{t / f_c})$ from category frequency $f_c$ and threshold $t$, assigning each
     image $r_i = \max_{c \in i} r_c$ so rare detection/segmentation classes appear reliably without
     over-sampling common classes.
3. **Tabular 1D augmentation (`core/data`)**: `FeatureNoiseTransform` (Gaussian perturbation scaled
   by per-column standard deviation), `FeatureDropoutTransform` (random feature masking with column
   mean or zero), and `MixUp-1D` (reusing `Data::MixUpTransform`), all implementing `BatchTransform`
   over `TableDataset` batches.
4. **`Data::OnlineBatchSelector` (`RHO-Loss` / `JEST`-style reducible-loss filtering; `core/data` + `layers/train`)**:
   - Reads a candidate super-batch of size $M \cdot B$ (e.g. $M = 4$), evaluates forward-only per-sample loss $\mathcal{L}_{\text{model}}(x, y)$ through a compiled `EvaluationStep` in `layers/train`, and scores each candidate by **Reducible Holdout Loss** (Mindermann et al., 2022):
     $$\mathcal{R}_{\text{RHO}}(x, y) = \mathcal{L}_{\text{model}}(x, y) - \mathcal{L}_{\text{holdout}}(x, y)$$
     where $\mathcal{L}_{\text{holdout}}(x, y)$ is a precomputed scalar `holdout_loss` batch role from a small proxy model trained on a held-out split (or `0` when using pure online hard-sample selection).
   - `Data::slice_batch_indices()` in `core/data` packs the top-$B$ highest-scoring indices into the active training `Batch`, discarding already-mastered easy samples and unlearnable mislabeled noise simultaneously.
5. **`Data::CurriculumSampler` and universal `sample_weight` (`core/data`)**:
   - `CurriculumSampler`: deterministic epoch-aware sampler ordering sample indices progressively from easy to hard using a per-sample scalar `difficulty` table (e.g. compression ratio or token length for language, object density or minimum box area for detection) with `linear`, `root`, or `step` pacing.
   - Optional **`sample_weight` (`[N]` float32)** role: standardized across `TableDataset`, `TaskDataset`, and `MixtureDataset` (matching Keras 3) so any dataset can supply per-sample loss weights read directly by `Train::Objective`.
6. **`DatasetAudit` (`core/data` + `vision/datasets`)**: A pre-flight inspection pass callable
   from `sushiai train --audit` or `sushiai audit <train.json>`, split cleanly along existing
   CMake dependencies (zero new edges):
   - **`core/data` (`Data::audit_dataset`)**: Detects non-finite (`NaN`/`Inf`) numeric features or
     regression targets, class imbalance ratios, invalid class indices outside `[0, C)`, and
     computes exact dataset **per-channel `mean` and `std`** statistics (preventing ImageNet
     normalization mismatch on custom medical, infrared, or satellite datasets).
   - **`vision/datasets` (`Vision::Datasets::audit_vision_split`)**: Reuses existing
     `PUBLIC_DEPENDS vision/codecs` and `PRIVATE_DEPENDS hash` to catch unreadable or zero-byte
     image files, corrupt masks, degenerate boxes (`w <= 0`, `h <= 0`, out-of-bounds coordinates),
     and exact duplicate file hashes shared between training and validation splits (split leakage).

## Module placement and include rules

Every dependency below matches the existing `CMakeLists.txt` DAG in `modules/`.

| Component | Owning module | Allowed includes | Forbidden includes (verified traps) |
| --- | --- | --- | --- |
| `PixelTransform`, `SpatialTransform`, `PartnerTransform`, `TransformChain`, geometric/photometric/policy transforms | `vision/imaging` | `failure`, `vision/imaging/*` (`seam` private) | `vision/codecs` (cycle), `vision/segment` (cycle), `core/data`, `layers/*`, `language/*`, `JPEG`/`PNG` headers |
| `JpegCompressionTransform` | `vision/codecs` | `failure`, `vision/imaging` (`JPEG::JPEG` private in `.cpp` only) | `vision/datasets`, `vision/segment`, exposing `<jpeglib.h>` in any `.hpp` |
| `CopyPasteTransform`, `TransformRegistry`, `AugMixDataset`, `MultiCropTransform`, `MultiScaleSchedule`, vision `DatasetAudit` | `vision/datasets` | `config`, `data`, `failure`, `shape`, `vision/codecs`, `vision/imaging` (`dtype`, `hash`, `seam`, `vision/segment` private) | `layers/nn`, `layers/train`, `vision/training`, `language/*` |
| `BatchTransform` (host + GPU lane), `MixUpTransform`, `CutMixTransform`, `MixUpCutMixSwitch`, `FeatureNoiseTransform`, `FeatureDropoutTransform`, `MixtureDataset`, `WeightedSampler`, `RepeatFactorSampler`, `CurriculumSampler`, `LoaderCursor`, `RepeatedSamplePolicy`, `slice_batch_indices`, core `DatasetAudit` | `core/data` | `config`, `dtype`, `failure`, `shape` (`allocation`, `execution`, `seam` private) | `layers/*`, `vision/*`, `language/*` |
| `AugMixJSDObjective`, `OnlineBatchSelector` (`RHO-Loss` scorer) | `layers/train` | `config`, `data`, `dtype`, `failure`, `graph`, `nn`, `optim`, `seam`, `shape` (`profile` private in `.cpp` only) | `vision/*`, `language/*`, `profile` in public headers |

## Literature and references

- Yun et al. (2019), *CutMix*; Zhang et al. (2018), *mixup*; Bochkovskiy et al. (2020), *YOLOv4* (Mosaic).
- Ghiasi et al. (2021), *Simple Copy-Paste is a Strong Data Augmentation Method for Instance Segmentation*.
- Muller and Hutter (2021), *TrivialAugment: Tuning-free Yet State-of-the-Art Data Augmentation*; Cubuk et al. (2020), *RandAugment*; Hendrycks et al. (2020), *AugMix*.
- Touvron et al. (2019), *Fixing the train-test resolution discrepancy (FixRes)*; Hoffer et al. (2020), *Augment your batch (Repeated Augmentation)*.
- Gupta et al. (2019), *LVIS* (Repeat Factor Sampling); Liu et al. (2016), *SSD* (MinIoURandomCrop); Mindermann et al. (2022), *Prioritized Training on Points that are Learnable, Worth Learning, and Not Yet Learnt* (RHO-Loss); Evans et al. (2024), *JEST*.
