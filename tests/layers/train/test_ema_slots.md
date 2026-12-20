# tests/layers/train/test_ema_slots.cpp


Suites: `Medium_EMASlots`.

Tests `Train::bind_ema_slots` of `ema_slots.hpp` over states built with
`NN::ModelState::from_entries` on the engine of the program.

## make_entry, mixed_entries, names_of

`make_entry` describes an entry of two elements under a name, a kind, an identity and an element
type. `mixed_entries` returns a float32 parameter `0.weight`, a float32 buffer `1.running_mean` and
an int64 buffer `1.batches`. `names_of` returns the names of a list of slots.

## AFloatParameterAndAFloatBufferAreSlotsInEntryOrder

The slots of the mixed state are `0.weight` and `1.running_mean`, in that order; the int64 buffer
is left out.

## ASlotSharesTheStorageOfItsTensor

Values written into the tensor of `0.weight` of the state are read back through the `source` of the
first slot.

## AStateWithNoFloatTensorIsRefused

A state that holds the int64 buffer alone returns `InvalidDescription` with "no float32 or float64
tensor".
