# modules/vision/detect/include/SushiAI/vision/detect/top_k.hpp

## select_top_k

Writes the indices of the k largest values, largest first. Equal values are listed by ascending
index and a NaN ranks below every number, by `ranks_above` of `float_order.hpp`, so the order is
total and a selection is the same on every platform. The whole index array is filled and partially
sorted, at a cost of `O(N log k)`; its storage is the caller's `indices` and is reused.

A k below 0 or above the value count stops the process.
