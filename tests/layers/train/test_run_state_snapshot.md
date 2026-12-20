# tests/layers/train/test_run_state_snapshot.cpp


Suites: `Small_RunStateSnapshot`, `Small_RunStateSnapshotKeeper`.

Tests `Train::RunStateSnapshot` of `run_state_snapshot.hpp`. The fixture is an `Optim::SGD` with a
rate of 0.25 and a momentum of 0.5 over one float32 slot of two ones, built by `make_pair_slot` of
`sweep_fakes.hpp`. SGD sets its buffer to the gradient on the first step and to
`0.5 * buffer + gradient` on a later one, then subtracts `0.25 * buffer` from the parameter. Every
value below is exact in float32.

| Step | Gradient | Buffer | Parameter |
| --- | --- | --- | --- |
| 1 | (1, -1) | (1, -1) | (0.75, 1.25) |
| 2 | (0.5, 0.25) | (1, -0.25) | (0.5, 1.3125) |

## ARestoreGivesAnOptimizerBackItsMomentumAndItsStepCount

The snapshot is taken behind step 1, step 2 runs, and the restore brings the buffer back to
(1, -1) and the step count back to 1.

## TheStepBehindARestoreRunsFromTheStateKept

Behind the restore a step with the gradient (0.5, 0.25) runs from the buffer (1, -1) again: the
buffer becomes (1, -0.25) and the parameter `(0.5, 1.3125) - 0.25 * (1, -0.25) = (0.25, 1.375)`.
A buffer left at its value behind step 2 would give (1, 0.125).

## ARestoreLeavesTheParameterAsItIs

The parameter is no run state. Behind the restore it still holds (0.5, 1.3125), its value behind
step 2.

## AKeeperIsHandedBackTheScalarsItListed

`ScalarKeeper` of `sweep_fakes.hpp` lists a count of 7 and a level of 0.375. Both are changed
behind the snapshot, and the restore sets them to 7 and 0.375 again.

## AKeeperThatCannotListItsStateFailsTheSnapshot

A keeper whose listing fails with `OutOfMemory` fails `take` with that status and its message.
