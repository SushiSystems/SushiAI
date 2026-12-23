# tests/vision/datasets/test_reader_dataset/test_worker_determinism.cpp

Sections over six detection images of one polygon each, and over seven images of one class and one
of another, read on the host.

## FourWorkersReadWhatOneWorkerReads

Under seed 5 with a shuffled order, every input and target byte of epochs 0 and 1 is the same with
one loader worker and with four: for `mosaic9`, for `copy_paste` with `mixup`, for the batch
transform `mixup_cutmix`, for `three_augment`, `rand_augment`, `trivial_augment` and `augmix`, and
for `repeat_factor` sampling.

## TheRareClassIsDrawnAtItsFactor

A `repeat_factor` threshold of 0.5 over eight images gives the one image of the rare class a factor
of 2: the epoch holds nine batches of one, two of them of that class.
