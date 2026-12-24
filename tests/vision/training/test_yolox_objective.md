# tests/vision/training/test_yolox_objective.cpp


Suites: `Small_YoloxObjective`, `Medium_YoloxOverfit`.

Tests `YoloxObjective` over the facts of `yolox_one_level_case.hpp`: one image on a 1 by 4 grid of
stride 8, one class. The `Small_` cases need no device.

### DeclaresEveryLeafAndTheL1Switch

With the default 15 L1 epochs, `declare` adds 10 leaves of the level, the foreground count and the
L1 switch. The class targets are `[1, 1, 4, 1]`.

### NoL1EpochsDeclareNoL1Leaf

With `l1_epochs` 0, the two L1 leaves and the switch are absent: 9 leaves.

### RefusesABatchOfZero

`make` refuses a batch of 0.

### RefusesABoxGainOfZero

`make` refuses a `box_gain` of 0 and names the key.

### HalvesTheLossOnOneBatch

Trains two stride-2 convolutions and a `decoupled_head` of two classes on one batch of two seeded
32 by 32 images with one box each, through `TwoPassDetectionStep`. After 100 steps of SGD at
0.005 with momentum 0.9, the loss is at most half the loss of the first step.
