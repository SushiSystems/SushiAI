# tests/applications/programs/source/test_model_inspection.cpp


Suite: `Small_ModelInspection`.

Tests `entry_bytes`, `total_state`, `inspect_model` and `print_model_inspection` of
`model_inspection.hpp`. No case builds an engine.

## mixed_inspection

Three records: the parameter `weight`, float32 `[2, 3]`, 6 scalars and 24 bytes; the parameter
`scale`, float64 `[4]`, 4 scalars and 32 bytes; the buffer `running`, int64 `[5]`, 5 scalars
and 40 bytes.

## ARecordTakesItsElementsTimesTheSizeOfItsType

`weight` takes `6 * 4 = 24` bytes and `scale` takes `4 * 8 = 32`.

## TheTotalsCountEachKindOnItsOwn, NoRecordGivesTotalsOfZero

The parameters total 2 tensors, 10 scalars and 56 bytes, and the buffers 1 tensor, 5 scalars
and 40 bytes. An empty span gives no record and totals of zero.

## TheTinyModelListsFourParametersAndNoBuffer

The model of the tiny run, linear 6 to 8, gelu, linear 8 to 4, holds
`6 * 8 + 8 + 8 * 4 + 4 = 92` float32 scalars in four parameters, 368 bytes, and no buffer.

## ARegistryWithoutTheRowsOfTheFileRefusesTheInspection

An empty node registry has no row for `linear`, so the inspection fails.

## TheTableHoldsARowARecordAndTheTotals

The name column is as wide as `running`, the longest name. The text holds the heading, the row
of `weight`, the row of `running` and the two lines of the totals.
