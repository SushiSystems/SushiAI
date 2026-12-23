# tests/layers/nn/test_adapter_slot.cpp

Suites: `Small_AdapterSlot`.

Tests `NN::AdapterSlot` in a `Linear`.

## AWalkOffersTheSlotUnderTheLayersName

The walk hands the slot callback the name of the layer, adapter or not.

## ACopyClonesTheAdapter

The copy of an adapted layer holds another adapter object.
