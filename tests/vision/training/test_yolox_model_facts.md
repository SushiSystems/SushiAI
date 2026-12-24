# tests/vision/training/test_yolox_model_facts.cpp


Suites: `Small_YoloxModelFacts`.

Tests `derive_yolox_model_facts` over hand-made output shapes of a 64 by 64 input. No case needs a
device.

### DerivesEveryLevelThePortsState

Levels of 8 by 8 and 4 by 4 give strides 8 and 16, 2 classes, 80 cells and the port names.

### RefusesAModelWithoutLevelZero

A model that publishes no output is refused, naming `level0.classes`.

### RefusesAPortOfAnotherRank

A port of rank 3 is refused, naming it.
