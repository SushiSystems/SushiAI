# tests/core/optim/test_step_scalars.cpp


Suites: `Small_StepScalars`, `Small_StepScalarsWriteLength`.

Tests that `StepScalars` holds a zeroed buffer at one address and rewrites it in place.

The buffer is allocated from the engine of a `HostExecutionBackend`, so the file is small. The
buffer is host-readable shared memory, so every case reads it through `device_pointer()` without a
copy. `compile_step_scalars.cpp` checks that the buffer cannot be copied.

## AZeroCountIsRefused

`make()` with a count of 0 fails with `InvalidDescription` and "at least one slot".

## ANewBufferHoldsZeros

A buffer of three slots reports `count()` 3, a non-null address and three zeros in float32 and in
float64.

## AWriteKeepsEveryValueAndItsFloat32Rounding

`write()` of 0.1, -2 and 0.999 leaves those doubles behind `double_device_pointer()` and `0.1f`, -2
and `0.999f` behind `device_pointer()`.

## AWriteKeepsTheAddress

`write()` leaves `device_pointer()` and `double_device_pointer()` where they were.

## AMoveKeepsTheAddress

A buffer moved into a new object keeps the two addresses taken before the move and its count.

## AWriteOfAnotherLengthIsRefusedWithBothCounts

`check_scalar_write(3, 2)` refuses with InvalidDescription and names "holds 3 slots" and "2 values".
`write()` stops the process on that refusal; the check is tested on values, so no child process runs.

## AWriteOfTheBuffersCountIsAccepted

`check_scalar_write(3, 3)` succeeds.

## AWriteAtReplacesOnlyItsRange

After a write of 0.5, -2 and 3.25, `write_at(1, {0.1})` leaves the buffer at 0.5, 0.1 and 3.25 in
both types.

## AWriteAtPastTheBufferIsRefusedWithItsNumbers

`check_scalar_range(3, 2, 2)` refuses with InvalidDescription and names "holds 3 slots", "2 values"
and "from slot 2". `write_at()` stops the process on that refusal.

## AWriteAtThatStartsPastTheBufferIsRefused

`check_scalar_range(3, 4, 0)` refuses with InvalidDescription and names "from slot 4".

## AWriteAtThatEndsAtTheLastSlotIsAccepted

`check_scalar_range(3, 1, 2)` succeeds.
