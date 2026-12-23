# convnext_tiny: ConvNeXt-T as a model file

`model.json` is ConvNeXt-T over `[224, 224, 3]` images with 1000 classes: a 4 by 4 stride 4 stem and
its `layernorm`, stages of 3, 3, 9 and 3 `convnext_block` rows at 96, 192, 384 and 768 channels, each
stage after the first behind a `layernorm` and a 2 by 2 stride 2 convolution, then `global_avgpool`,
`layernorm` and `linear`. Stochastic depth rises from 0 to 0.1. It builds into 28,589,128 parameters,
the published count. There is no C++ in this directory, no training or evaluation file, and no run on
data has been made with this model.

`NN::build_model` builds it over the registry that `NN::register_layers` and
`Vision::register_nodes` fill; `tests/vision/registration/test_registration/test_backbones.cpp` pins
the count and overfits one batch.
