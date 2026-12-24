# tests/vision/detect/yolox/test_simota_config.cpp


Suites: `Small_SimOTAConfig`.

Tests `validate_simota_config`. No case needs a device.

### AcceptsTheDefaultsAndAnIouWeightOfZero

The default settings pass, and so does an `iou_weight` of 0.

### RefusesARadiusThatIsNotAboveZero

A `center_radius` of 0 or NaN is refused, naming the key.

### RefusesACandidateCountOfZero

A `candidate_topk` of 0 is refused, naming the key.

### RefusesANegativeIouWeight

An `iou_weight` of -1 is refused, naming the key.
