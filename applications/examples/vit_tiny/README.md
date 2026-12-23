# vit_tiny: a Vision Transformer as a model file

`model.json` is a ViT-Tiny classifier over `[224, 224, 3]` images with 1000 classes: a `patch_embed`
row of 16 by 16 patches into 192 channels, twelve `vit_block` rows of three heads with stochastic
depth from 0 to 0.1, a `layernorm`, a `token_pool` and a `linear` head. Positions come from the 2D
rotary embedding of the blocks, so the file holds no position table and no class token. It builds
into 5,684,008 parameters. There is no C++ in this directory, no training or evaluation file, and no
run on data has been made with this model.

`NN::build_model` builds it over the registry that `NN::register_layers` and
`Vision::register_nodes` fill; `tests/vision/registration/test_registration/test_backbones.cpp` pins
the count and overfits one batch.
