# tests/core/graph/test_anchor_slot.cpp

Suite: `Small_AnchorSlot`.

## TheAttributesHoldTheSlot

Slot 2 of plain offsets, with a scale of 1.05, strides of 8 and 16 and an anchor of 12.5 by 33, is
written with `anchor_slot_attributes` and read with `read_anchor_slot`. Every member comes back
unchanged.
