# modules/vision/imaging/include/SushiAI/vision/imaging/sample_source.hpp


## SampleSource

The seam between a pipeline and a dataset: a count, and a `load` that returns one decoded image at its stored resolution, with one
or three channels, and its `FileLabels`. A source over a directory of raw image files and label
files is not declared in this module.
