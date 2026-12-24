# tests/vision/training/test_yolox_objective_factory.cpp


Suites: `Small_YoloxObjectiveFactory`.

Tests `build_yolox_objective` and `make_yolox_objective` over a 64 by 64 model of one stride-8
level and two classes. No case needs a device.

### DerivesTheFactsFromThePorts

Two classes, one level of stride 8, no image weights.

### ASectionWithSampleWeightReadsTheWeights

`sample_weight: true` makes the objective read the weights.

### RefusesAModelWithoutATask

A context whose task is null is refused.

### RefusesAKeyItDoesNotRead

`reg_max` is refused by name.

### RefusesDataOfAnotherClassCount

Data of 5 classes against ports of 2 is `Incompatible`.

### TheRegistryFactoryNamesTheRowInARefusal

`make_yolox_objective` puts the row's name before the refusal.
