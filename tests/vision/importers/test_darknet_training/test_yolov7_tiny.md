# tests/vision/importers/test_darknet_training/test_yolov7_tiny.cpp


Suites: `Medium_DarknetYolov7TinyTraining`, in `sushiai_vision_tests`.

The fixture `DarknetTrainingTest` reads `yolov7-tiny.cfg`, `yolov7-tiny.weights` and two runs under
`references/` in the directory `SA_REFERENCE_DATA_DIR` names: `yolov7_tiny_plain_pool_thresh_0p01`,
one image of YOLOv7-tiny with its deltas and assignments, and `yolov7_tiny_train_step`, one training
step of two images. The box loss is `BoxLoss::CompleteIoU` and the objectness target is
`ObjectnessTarget::BestIoU`. Every case is skipped without its files.

The run of 2026-10-12 on this model set the bounds of the step cases: each bound that run exceeded
is now about 1.5 times the largest difference it measured. `test_darknet_yolov3_tiny_training.cpp`
above gives the two differences from the reference that cause them.

Every bound below is a multiple of the float unit roundoff u, 2^-24: the smallest power
of two not tighter than the decimal bound the measured differences set.

## TheTrainingOptionsMatchTheDumpedSettings

The options read from the cfg hold the box loss and the objectness target above, and the weights and
thresholds that the descriptions of the dump hold.

## TheDeltaOfADumpedHeadMatchesDarknet

The delta is computed on the host from each dumped head of `yolov7_tiny_plain_pool_thresh_0p01`. Its
assignments equal the dumped ones exactly, a box entry is within 32 u absolute plus 2048 u relative of
the dumped delta and every other entry within 32 u, and the stored cost agrees to 256 u relative.

## TheDeltaOfATwoImageHeadMatchesDarknet

The same computation over each dumped head of `yolov7_tiny_train_step` is compared with the delta
that run dumped, under the same bounds, and the stored cost to 256 u relative.

## TheHeadsUnderBatchStatisticsMatchDarknet

Each head of the Separate model under batch statistics is within 524288 u absolute plus 2048 u
relative of the dump, and the [yolo] output computed from it within 524288 u absolute plus 2048 u
relative. The largest differences measured were 0.0128 and 0.0197.

## TheDeltasOfTheStepMatchDarknet

The deltas the step fed are compared with the dumped ones: a box entry within 32768 u absolute plus
4096 u relative, any other entry within 131072 u; the largest differences measured were 0.00094
and 0.0049. The summed cost and its mean over the heads are
compared with the layer costs and the network cost to 32768 u relative. The bounds do not cover a slot
that crosses the ignore threshold.

## TheUpdatesOfTheHeadConvolutionsMatchDarknet

The weight and bias gradients of the convolution before each head, times minus the batch, are
compared with the dumped updates. The bound is 131072 u of the dump's largest
magnitude plus 32768 u of the entry; the largest difference measured was 4.4e-3 of that magnitude.

## TheFirstConvolutionReceivesAGradient

The weight, the scale and the shift of the first convolution each have a finite gradient that is
not zero after one step. The dumped updates of that layer are not the gradient and are not
compared; `test_darknet_yolov3_tiny_training.cpp` above says why.

## TheGradientsAreTheSlopesOfTheStep

The check is the one [`test_yolov3.md`](test_yolov3.md) describes, run on this model.

## TheRollingStatisticsAfterOneStepMatchDarknet

The check is the one [`test_yolov3.md`](test_yolov3.md) describes, run on this model.

## TheCostOfOneBatchFallsUnderATenth

100 steps on the batch and the truth of `yolov7_tiny_train_step` bring the stored cost of the
Separate model below 0.1 of the first step's at some step, with no slot ignored, for the reason
[`test_yolov7.md`](test_yolov7.md) gives. On an RTX 3080 Ti the lowest cost is 0.055 of 30.7.

Under the cfg's threshold, 0.7, neither program reaches a tenth: 200 steps took CPU Darknet from
30.72 to 6.93 and SushiAI from 30.71 to 6.63.
