# imaging

The host-side data pipeline of the detection and segmentation models: label parsing, the raw image
file, resize, letterbox, mosaic, random affine, HSV jitter and horizontal flip, composed by
`TransformChain` into training samples; `FitPipeline` of `vision/datasets` composes the validation
ones. Everything works on `uint8` pixels and `float` boxes in host
memory. Nothing here reaches an engine, SYCL or a third-party library, so every unit is tested
without a device. The module depends on `failure`, on `hash` for the splitmix64 finaliser, on `seam` for the allocation guard of
`apply_affine_nearest` and on the C++ standard library. Its public headers return a `Status` or
a `Result` and include `<SushiAI/failure/status.hpp>` and `<SushiAI/failure/result.hpp>`.

Each header has one source under `modules/vision/imaging/source/` and one test file under
`tests/vision/imaging/`, named `test_<header>.cpp` and compiled into
`sushiai_vision_tests`. `partner_source.hpp` is an interface with no source and no test.
`modules/vision/imaging/source/bilinear.hpp` and `bilinear.cpp` are private and hold the
fixed-point arithmetic the resize, the letterbox and the warp share.

What each transform computes, and the paper or the arithmetic it comes from, is in
[`IMAGING_RULES.md`](../../../docs/design/DATASETS/IMAGING_RULES.md). The interfaces of the stages are
in [`AUGMENTATION.md`](../../../docs/design/DATASETS/AUGMENTATION.md). The sample cache of
`vision/datasets` decodes each image once into the raw file of `raw_cache.hpp`.

## Module facts

**Layout.** An image is height by width by channels, row-major, channels innermost (HWC).

**Channel order and count.** A three-channel image is RGB, red at channel 0, in every function
of the module. This module never holds BGR: `read_raw_image_pixels` swaps a BGR file as it reads
it. Every sample a pipeline produces has three channels. A source may hand over one channel, and the
pipeline expands it with `expand_gray` at load. A source image with two or four channels is refused.

**Where float begins.** Outside the module. A pipeline returns `uint8` RGB in HWC, which is
already the layout of the model's NHWC input. The caller that assembles a batch stacks the
images and converts them with the model file's `normalise` (`write_batch_inputs` in
`vision/datasets`), which defaults to a division by 255.

**Coordinates.** Pixel (x, y) is the point (x, y), and an image of width W spans [0, W]. The
warp, the boxes and the polygons use the same convention, so a box edge at x maps where pixel x
maps. The resize alone uses pixel centres at x + 0.5.

**Labels.** One object is a class, a box and an outline, which is one polygon per part of the
object; `LabelSet` holds the three lists and keeps them the same length. `NormalizedBox` is the file form, centre and extent as fractions of
the image. `PixelBox` is two corners in pixels. Every transform takes and returns `Labels`, the
pixel form, in the coordinates of its own input and output image. The pipeline calls
`to_pixel_labels` once, right after the load, with the loaded size.

**Arithmetic.** Boxes and polygons are `float`. Pixel kernels
are integer arithmetic with positions computed in `double`. The library is built with
`-ffp-contract=off`, so no product and sum is fused, and a seed gives the same sample on every
platform.

**Transform shape.** Each transform has a settings struct the caller fills, a `validate_`
function that returns `InvalidDescription` for a setting out of range, a plan struct that holds everything the
transform will do, a `plan_` function that calls `validate_`, then makes every random draw, and
`apply_` functions that are pure: one for the image, one for the labels. A test checks the
draws by reading the plan, and replays a transform by passing the same plan twice. A pipeline
calls every `validate_` in its `make`, so a bad setting is refused on the caller's thread before
any image is loaded.

Three transforms differ from that shape, each for a stated reason. `plan_letterbox` takes no
generator because a letterbox draws nothing, and `validate_letterbox` accepts everything because
neither of its two fields has an invalid value. `apply_hsv` has no label function because a
colour change moves no label. Mosaic has two steps before `apply_`, `draw_mosaic` and
`plan_mosaic`, because the partner indices must be drawn before the partner images can be
loaded and the placement needs their sizes.

**Sources and destinations.** An image `apply_` reads an `ImageView` and writes an `Image` the
caller owns. It calls `check_source` before it touches the destination, and that function is
the one aliasing rule of the module: the source has pixels, a valid size and a valid channel
count, and reads no byte of the destination's allocation. A view of some rows of the
destination is refused like the destination itself. The whole allocation counts, not the
current size, because an `Image` keeps its bytes when it is reset to a smaller size. An image
`apply_` allocates nothing once its destination has grown to size, so a pipeline reuses its
buffers for a whole epoch; the two exceptions are the tap tables of the resize and of the warp,
one small vector per axis and per call.

**A plan and its image.** A plan made for an image holds that image's size as `source`, and its
image `apply_` stops the process unless the view has exactly that size: `AffinePlan`, `FlipPlan` and
`LetterboxPlan` do. `MosaicPlan` holds a placement per patch and checks each against its patch.
`HSVPlan` holds three gains and fits any image.

**Errors.** A check on the content of a description returns a `Status`: a setting or a plan
out of range, a file that is not what its header says, a source that returns no pixels. A check
on a handle or on call order stops the process through `SA_FATAL_IF`: a view that fails
`check_source`, a plan applied to an image of another size, an index outside a source, an
`Image` of a size outside the bounds. Every message opens with the name of the public function
that was called, a colon and a space: `apply_flip: `, `Image::reset: `,
`Image::reset: `, and `Image: ` for a constructor. A setting rejected through a
`plan_` function carries the `validate_` name. A size is printed as `{height}x{width}`. One
predicate, `is_valid_size`, holds the [1, `K_MAX_IMAGE_SIDE`] rule. `DatasetPartners` has
a private constructor and a static `make` that returns a `Result`, because a constructor cannot return a status.

## image.hpp

[`include/SushiAI/vision/imaging/image.md`](include/SushiAI/vision/imaging/image.md) describes it.

## random.hpp

[`include/SushiAI/vision/imaging/random.md`](include/SushiAI/vision/imaging/random.md) describes it.

## boxes.hpp

[`include/SushiAI/vision/imaging/boxes.md`](include/SushiAI/vision/imaging/boxes.md) describes it.

## polygon.hpp

[`include/SushiAI/vision/imaging/polygon.md`](include/SushiAI/vision/imaging/polygon.md) describes it.

## label_set.hpp

[`include/SushiAI/vision/imaging/label_set.md`](include/SushiAI/vision/imaging/label_set.md) describes it.

## resize.hpp

[`include/SushiAI/vision/imaging/resize.md`](include/SushiAI/vision/imaging/resize.md) describes it.

## gray.hpp

[`include/SushiAI/vision/imaging/gray.md`](include/SushiAI/vision/imaging/gray.md) describes it.

## letterbox.hpp

[`include/SushiAI/vision/imaging/letterbox.md`](include/SushiAI/vision/imaging/letterbox.md) describes it.

## darknet_resize.hpp

[`include/SushiAI/vision/imaging/darknet_resize.md`](include/SushiAI/vision/imaging/darknet_resize.md) describes it.

## darknet_letterbox.hpp

[`include/SushiAI/vision/imaging/darknet_letterbox.md`](include/SushiAI/vision/imaging/darknet_letterbox.md) describes it.

## darknet_augment.hpp

[`include/SushiAI/vision/imaging/darknet_augment.md`](include/SushiAI/vision/imaging/darknet_augment.md) describes it.
The three darknet units follow the Darknet C code, which is in the public domain: its corner-to-corner
resize, its `letterbox_image` and the crop jitter and colour distortion of its detector training. They
share nothing with `resize_bilinear`, `plan_letterbox` or the HSV jitter of `plan_hsv`, except that
the colour distortion draws an `HSVPlan` and applies it with `apply_hsv`.

## fit_transform.hpp

[`include/SushiAI/vision/imaging/fit_transform.md`](include/SushiAI/vision/imaging/fit_transform.md) describes it.

## flip.hpp

[`include/SushiAI/vision/imaging/flip.md`](include/SushiAI/vision/imaging/flip.md) describes it.

## hsv.hpp

[`include/SushiAI/vision/imaging/hsv.md`](include/SushiAI/vision/imaging/hsv.md) describes it.

## affine.hpp

[`include/SushiAI/vision/imaging/affine.md`](include/SushiAI/vision/imaging/affine.md) describes it.

## affine_nearest.hpp

[`include/SushiAI/vision/imaging/affine_nearest.md`](include/SushiAI/vision/imaging/affine_nearest.md) describes it.

## partner_source.hpp, dataset_partners.hpp

[`include/SushiAI/vision/imaging/partner_source.md`](include/SushiAI/vision/imaging/partner_source.md) describes it.

## in_memory_sample_source.hpp, in_memory_mask_source.hpp, in_memory_partner_source.hpp

The in-memory adapters of the three seams. `InMemorySampleSource` and `InMemoryMaskSource` hold the
images, labels and masks added to them and hand back copies by index; a scripted failure makes one
index fail to load. `InMemorySampleSource::loads()` returns the indices `load()` was called with, in
call order. `InMemoryPartnerSource` replays a scripted list of `MosaicPartners` and takes
exactly three draws per call. All three are header-only, read no file and are tested by
`tests/vision/imaging/test_in_memory_*.cpp`.

## mosaic.hpp

[`include/SushiAI/vision/imaging/mosaic.md`](include/SushiAI/vision/imaging/mosaic.md) describes it.

## labels.hpp

[`include/SushiAI/vision/imaging/labels.md`](include/SushiAI/vision/imaging/labels.md) describes it.

## raw_cache.hpp

[`include/SushiAI/vision/imaging/raw_cache.md`](include/SushiAI/vision/imaging/raw_cache.md) describes it.

## rectangle.hpp

[`include/SushiAI/vision/imaging/rectangle.md`](include/SushiAI/vision/imaging/rectangle.md) describes it.

## sample_source.hpp

[`include/SushiAI/vision/imaging/sample_source.md`](include/SushiAI/vision/imaging/sample_source.md) describes it.

## Transform interfaces and chain

A stage is one of three interfaces: `PixelTransform` changes bytes alone, `SpatialTransform` moves
pixels and takes the labels and the mask along in a `SampleCanvas`, and `PartnerTransform` also
loads other samples through a `PartnerContext`. `TransformChain` runs stages in order, each behind a
`StageGate` (probability, first epoch, end epoch, closing epochs of the run), drawing from one
generator per sample (`StreamPolicy::Shared`) or one per stage (`PerStage`). `mosaic_transform.hpp`,
`affine_transform.hpp`, `hsv_transform.hpp` and `flip_transform.hpp` are the stages of
the default detection pipeline. `reference_order.hpp` states the order they run in, for
the datasets module's preset. `SpatialTransform` and `PartnerTransform` refuse a kind of sample
through `check_content`, which `TransformChain` asks of every stage before a run.

| Header | Stage |
| --- | --- |
| `full_affine_transform.hpp` | Rotation, shear, perspective, scale and translation |
| `random_resized_crop_transform.hpp` | Crop of a drawn area and ratio, resized |
| `min_iou_crop_transform.hpp`, `object_centric_crop_transform.hpp` | Crops that keep objects |
| `vertical_flip_transform.hpp`, `rot90_transform.hpp`, `elastic_transform.hpp` | Geometry |
| `aspect_pad_transform.hpp` | Aspect-preserving resize and pad |
| `random_erasing_transform.hpp`, `coarse_dropout_transform.hpp`, `grid_mask_transform.hpp` | Occlusion |
| `color_jitter_transform.hpp`, `grayscale_transform.hpp`, `sharpness_transform.hpp` | Colour |
| `gaussian_blur_transform.hpp`, `motion_blur_transform.hpp`, `sensor_noise_transform.hpp` | Blur and noise |
| `tone_transform.hpp`, `clahe_transform.hpp` | Gamma, auto contrast, equalise, posterize, solarize, CLAHE |
| `mosaic9_transform.hpp`, `partner_mixup_transform.hpp` | Nine-tile mosaic, detection MixUp |
| `magnitude_policy_transform.hpp` | RandAugment and TrivialAugmentWide |
| `augmix_transform.hpp` | AugMix; refuses boxes and masks |
| `one_of_pixel_transform.hpp` | One of several pixel stages, as 3-Augment |

## Limits

- **Resize.** The kernel reads two pixels per axis at every scale, with 11-bit weights, so a strong
  reduction aliases. The mapping between pixel centres is the one OpenCV documents for
  `INTER_LINEAR`; the levels were not compared with OpenCV's.
- **Warp and colour.** The warp and the HSV conversion follow the formulas of `IMAGING_RULES.md`. Their
  levels were not compared with `warpAffine` and `cvtColor`.
- **Mosaic.** The three partners are loaded again through the `SampleSource` for every mosaic. Nothing
  keeps a decoded image between samples.
