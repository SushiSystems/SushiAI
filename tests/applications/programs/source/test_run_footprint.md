# tests/applications/programs/source/test_run_footprint.cpp


Suites: `Small_RunFootprint`, `Medium_RunFootprint`.

Tests `arena_bytes`, `total_bytes` and `measure_footprint` of `run_footprint.hpp`. The medium
cases prepare the tiny run of `tiny_run_files.hpp` on a `HostExecutionBackend`, the backend
`sushiai inspect training` builds on: a model of 92 float32 scalars, 368 bytes, trained by
`adamw`.

## TheArenaBytesAreTheSumOverTheArenas, TheTotalAddsEveryHolderAndTheArenas

Arenas of 1024 and 512 bytes sum to 1536, and no arena to 0. Holders of 1, 2, 4, 8 and 16 bytes
with arenas of 32 and 64 total 127.

## TheTinyRunHoldsItsParametersAGradientEachAndTwoMoments

The parameters take 368 bytes and there is no buffer. Each parameter has one gradient of its
own shape, 368 bytes together. `adamw` keeps a first and a second moment a parameter, 736
bytes. No other keeper holds a tensor, and the plan of the step asks for at least one arena.

## TheAverageOfAFileHoldsOneMoreCopyOfTheWeights

With `"ema": {"decay": 0.5, "warmup_tau": 0}` the average is a keeper with one tensor a
parameter, 368 bytes. The optimizer state stays at 736.
