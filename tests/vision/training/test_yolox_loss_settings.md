# tests/vision/training/test_yolox_loss_settings.cpp


Suites: `Small_YoloxLossSettings`.

Tests `read_yolox_loss_settings` and the validation it runs. No case needs a device.

### ASectionWithoutTheKeysHoldsTheDefaults

A box gain of 5 and 15 L1 epochs.

### ReadsAStatedGainAndL1Epochs

A gain of 2.5 and 0 L1 epochs are read as stated.

### RefusesValuesOutOfRange

A `box_gain` of 0, an `l1_epochs` of -1 and one of 1.5 are each refused, naming the key.
