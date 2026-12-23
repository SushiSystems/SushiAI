# tests/vision/registration/test_registration/test_backbones.cpp

Suites: `Medium_BackboneFile`, `Large_BackboneOverfit`. Each runs once per model file.

Tests `applications/examples/vit_tiny/model.json` and
`applications/examples/convnext_tiny/model.json`. The parameter counts are published counts:
ConvNeXt-T has 28,589,128, and DeiT-Ti has 5,717,416, from which the file removes the 37,824
position embeddings and the 192 class token and adds 4,608 LayerScale gains. No weights are read.

## BuildsToTheParameterCountOfTheReference

The file is built and traced over one image at 224 by 224, and the parameters its state lists
are summed.

## OverfitsOneBatchFromItsModelFile

Two noise images with two different classes are trained for 100 AdamW updates, the ViT at 64 by
64 and the ConvNeXt at 32 by 32 pixels. The last loss is below a tenth of the first. It is
`large`, because a run compiles and replays the whole backbone.
