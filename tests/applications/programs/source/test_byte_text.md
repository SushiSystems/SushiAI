# tests/applications/programs/source/test_byte_text.cpp


Suite: `Small_ByteText`.

Tests `byte_text` of `byte_text.hpp`, the text `sushiai inspect` prints for a count of bytes.

## ACountIsPrintedInTheLargestUnitItFills

Six rows. 0 and 1023 print as `0 bytes` and `1023 bytes`. 1024 is `1.00 KiB (1024 bytes)` and
1536 is `1.50 KiB (1536 bytes)`. `2^20` is `1.00 MiB (1048576 bytes)`, and `3 * 2^30` is
`3.00 GiB (3221225472 bytes)`.
