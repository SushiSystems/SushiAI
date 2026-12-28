# tests/vision/importers/test_darknet_training/test_yolov3.cpp


Suites: `Large_DarknetYolov3Training`, in `sushiai_vision_tests`.

The fixture `DarknetTrainingTest` reads `yolov3.cfg`, `yolov3.weights` and two runs under
`references/` in the directory `SA_REFERENCE_DATA_DIR` names: `yolov3`, one image of YOLOv3 with its
deltas and assignments, and `yolov3_train_step`, one training step of two images. The box loss is
`BoxLoss::SquaredError` and the objectness target is `ObjectnessTarget::One`. Every case is skipped
without its files.

The run of 2026-10-12 on this model set the bounds of the step cases, by the owner's ruling of that
day: each bound that run exceeded is now about 1.5 times the largest difference it measured. The
heads were 0.176, 0.228 and 0.243 from the dump on values near 30 to 49, the [yolo] outputs at most
0.0261, a box entry of the delta 0.00235 and any other entry 0.0039, the costs 1.24e-3 relative,
and an update of a head convolution 0.0091 of the dump's largest magnitude. The two differences
`test_darknet_yolov3_tiny_training.cpp` above describes are the likely cause; where the difference
grows, layer by layer, is not measured on this model.

Every bound below is a multiple of the float unit roundoff u, 2^-24: the smallest power
of two not tighter than the decimal bound the measured differences set.

## TheTrainingOptionsMatchTheDumpedSettings

The options read from the cfg hold the box loss and the objectness target above, and the weights and
thresholds that the descriptions of the dump hold.

## TheDeltaOfADumpedHeadMatchesDarknet

The delta is computed on the host from each dumped head of `yolov3`. Its assignments equal the
dumped ones exactly, every entry is within 32 u of the dumped delta, and the stored cost agrees to
256 u relative.

## TheDeltaOfATwoImageHeadMatchesDarknet

The same computation over each dumped head of `yolov3_train_step` is compared with the delta that
run dumped, under the same bounds, and the stored cost to 256 u relative.

## TheHeadsUnderBatchStatisticsMatchDarknet

Each head of the Separate model under batch statistics is within 8388608 u absolute plus 2048 u relative
of the dump, and the [yolo] output computed from it within 1048576 u absolute plus 2048 u relative.

## TheDeltasOfTheStepMatchDarknet

The deltas the step fed are compared with the dumped ones: a box entry within 65536 u absolute plus
4096 u relative, any other entry within 131072 u. The summed cost and its mean over the heads are
compared with the layer costs and the network cost to 65536 u relative. The bounds do not cover a slot
that crosses the ignore threshold.

## TheUpdatesOfTheHeadConvolutionsMatchDarknet

The weight and bias gradients of the convolution before each head, times minus the batch, are
compared with the dumped updates. The bound is 262144 u of the dump's largest magnitude plus 32768 u of
the entry.

## TheFirstConvolutionReceivesAGradient

The weight, the scale and the shift of the first convolution each have a finite gradient that is
not zero after one step. The dumped updates of that layer are not the gradient and are not
compared; `test_darknet_yolov3_tiny_training.cpp` above says why.

## TheGradientsAreTheSlopesOfTheStep

The parameters are split into a quarter of the depth each, the kernels apart from the scales and
shifts. Each group moves along its own gradient and back, by the distance at which the gradient
predicts a rise and a fall of 0.03, and a step runs from each place. The central difference of the two is
within 0.03 of what the gradient predicts, as a share; the six models measured at most 0.009 from it. A
smaller move drowns in float rounding: at 0.003 YOLOv4 lies 0.077 off. The deltas are held at those of the first step, so
the slope is that of the mean over the batch of minus delta times head, which the step descends. Darknet
dumps no gradient of the layers before a head, so this is the only check of theirs.

## TheRollingStatisticsAfterOneStepMatchDarknet

The rolling mean and variance of the first batch norm equal the dump before the step, and the mean
is within 256 u of the dump after one blend. The variance after the blend is checked twice at the
same 256 u, each time against a variance the test computes on the host from the batch and the
convolution's weight: ours against the sum in double, and the dump's against the sum taken term by
term in float32. The dump's variance is the float32 sum, which sits 1.0e-4 to 2.3e-4 below the sum
in double on YOLOv3-tiny, so the two are not compared directly.

## TheCostOfOneBatchFallsUnderATenth

200 steps on the batch and the truth of `yolov3_train_step` bring the stored cost of the Separate
model below 0.1 of the first step's at some step.
