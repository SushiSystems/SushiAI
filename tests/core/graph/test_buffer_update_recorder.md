# tests/core/graph/test_buffer_update_recorder.cpp

**Describes:** `tests/core/graph/test_buffer_update_recorder.cpp`, `modules/core/graph/include/SushiAI/graph/buffer_update_recorder.hpp`

Suites: `Small_BufferUpdateRecorderCount`, `Small_BufferUpdateBlend`, `Small_BufferUpdateSlots`.

The recorder blends each buffer's batch statistic into its running buffer, once per replay. The
cases check how many tasks it records and the value one replay leaves behind. Every suite runs on
the engine of a `HostExecutionBackend`, and a replay is the replay of the `StepTasks` that backend
hands out.

## HostBlend

`HostBlend` owns the `HostExecutionBackend` and `replay_once`, which replays a `StepTasks` once with
a report of its own. The two fixtures derive from it.

## SlotCountRow

`SlotCountRow` holds a slot count and the number of tasks a recorder of that many slots records.

## BlendRow

`BlendRow` holds one running element and the batch element blended into it.

## OneTaskForSixteenSlotsAndNoneForNoSlot

Each row builds a recorder over that many slots of two float64 elements and records it into the
tasks of the backend. `slot_count()` is the row's count, and `record_into_step` returns 0 for no slot,
1 for one and for sixteen, and 2 for seventeen.

## OneReplayBlendsTheSourceIntoTheTarget

One slot over one float64 element. After one replay the element equals
`(1 - momentum) * running + momentum * source_scale * batch`, with momentum 0.1 and a source scale
of 2, within three rounded operations of double: a weight rounds, its product rounds, and one sum
joins the two products. The rows are the pairs
(1, 0.25), (-2, 3), (0.5, -1) and (4, 2).

## EachSlotOfATaskMovesByItsOwnWeights

Five slots of 1, 3, 5, 7 and 9 elements share one task, with momenta 0, 0.25, 0.5, 0.75 and 1. Every
value is exact in binary, so each target equals its own blend.

## ATargetGivenTwiceIsBlendedTwiceInOrder

Two slots name one target of 8: the first moves it halfway to 4, the second a quarter of the way from 6
to 16. The two do not share a task, and the result is 8.5; the other order would give 7.

## AMomentumOfOneReplacesANaN

The target holds a NaN and its momentum is 1. The weight of what it holds is 0, so the source replaces
it.
