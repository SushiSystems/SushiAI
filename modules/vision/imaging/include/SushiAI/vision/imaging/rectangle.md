# modules/vision/imaging/include/SushiAI/vision/imaging/rectangle.hpp


Validation reads images of many shapes. Batches of images with near aspect ratios need little padding,
so the images are ordered by ratio and each batch gets a shape of its own.

## plan_rectangular_batches

1. Sort the dataset indices by rising `height / width`, in `double`. The sort is stable: equal ratios
   stay in dataset order.
2. Cut the order into batches of `batch_size`; the last may hold fewer.
3. For each batch take the largest fitted height and the largest fitted width, where the fitted size of
   an image is `fit_within(size, square_size(image_size))`.
4. Each side of the shape is `stride * ceil(largest fitted side / stride + pad)`.

The shape holds every fitted image of its batch, so a letterbox to it with `scale_up` off keeps such an
image at ratio 1 and only pads.

A batch of images 480 high and 640 wide at `image_size` 640, `stride` 32 and `pad` 0.5 gets
`32 * ceil(15.5)` by `32 * ceil(20.5)`, which is 512 by 672.

`shapes[b]` is the letterbox target of batch `b`, and `shape_at(position)` that of the image at a
position of `order`.

## Settings and failures

| `RectangleSettings` | Default | Accepted |
| --- | --- | --- |
| `image_size` | 640 | `[1, K_MAX_IMAGE_SIDE]` |
| `batch_size` | 32 | Above 0 |
| `stride` | 32 | Above 0 |
| `pad` | 0.5 | Finite and not negative, in strides |

`validate_rectangle` returns `InvalidDescription` for any other value. `plan_rectangular_batches` also
returns it for a dataset without images, an image with a side outside `[1, K_MAX_IMAGE_SIDE]` and a
batch side above `K_MAX_IMAGE_SIDE`; it returns `OutOfMemory` when an allocation fails.
