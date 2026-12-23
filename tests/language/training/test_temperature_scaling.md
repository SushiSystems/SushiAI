# tests/language/training/test_temperature_scaling.cpp

Suite: `Small_LanguageTrainingTemperatureScalingNames`.

`language/training/temperature_scaling.hpp` keeps the deprecated names of `train/calibration.hpp`.

## TheLanguageNamesAreTheTrainNames

Each constant equals the one of `Train` and each function name is the same function, so a caller
of the old name runs the code `tests/layers/train/test_calibration.cpp` tests.
