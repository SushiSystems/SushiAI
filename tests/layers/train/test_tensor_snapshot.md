# tests/layers/train/test_tensor_snapshot.cpp


Suites: `Small_TensorSnapshot`, `Small_TensorSnapshotDefault`.

Tests `Train::TensorSnapshot` of `tensor_snapshot.hpp` on the host backend. The fixture allocates
a float32 tensor of two rows by three holding `K_FIRST` and a float64 tensor of two elements
holding `K_SECOND`; every value is written by the case, so each expected value is one of those
two lists.

## ARestoreWritesBackWhatTheTensorsHeld

A snapshot is taken, both tensors are overwritten with nines, and the restore brings back
`K_FIRST` and `K_SECOND`.

## ARestoreMayBeRepeated

The tensors are overwritten and restored twice from one snapshot; the second restore brings back
the same values as the first.

## ASnapshotCountsItsTensorsAndBytes

The snapshot holds 2 tensors and `6 * 4 + 2 * 8 = 40` bytes: six float32 elements and two
float64 ones.

## ASnapshotOfNoTensorRestoresNothing

A snapshot of an empty span holds 0 tensors and 0 bytes, and its restore leaves the float32
tensor at `K_FIRST`.

## ADefaultSnapshotHoldsNothing

A default snapshot holds 0 tensors and restores without failing.
