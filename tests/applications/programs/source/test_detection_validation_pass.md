# tests/applications/programs/source/test_detection_validation_pass.cpp


Suite: `Medium_DetectionValidationPass`.

Tests the validation pass an anchor run builds, over the tiny_yolo fixture: `prepare_run` builds
the setup, and the pass is made through the `validation_of` form of the anchor row, over a
training file whose `validation` block reads the fixture again. No update runs before the first
two cases, so the weights are those the model started with.

## validated_spec, pass_of

`validated_spec(checkpoint, batch_size)` returns the fixture's training file with a `validation`
block of that batch size, at version 7, the first that reads the block. `pass_of` builds the pass
over the setup of the harness.

## APassReportsMapAtHalfAndOverTheThresholds

A pass returns `map50` and `map50_95` in that order. The values depend on the initial weights, so
the case bounds them: `map50_95` is the mean of the precision over the IoU thresholds from 0.5 to
0.95, so it lies between 0 and `map50`, and `map50` is at most 1.

## DataOfAnotherBatchSizeIsRefused

Validation batches of 4 against training batches of 2 are `Incompatible` naming both sizes.

## ATrainingRunPrintsTheMapOfItsValidation

The whole program assembly trains one epoch with the block stated, and prints the validation line
of epoch 1 with `map50`, which covers the preparation, the lifecycle and the detection loop.
