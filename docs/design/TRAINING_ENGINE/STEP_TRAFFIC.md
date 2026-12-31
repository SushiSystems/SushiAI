# What a training step moves between host and device

Companion to [README.md](README.md), phase 19, which is a proposal and not built. A step waits for
the device seven times, and one wait is enough. This page names the waits, what they cost and a way
to take six of them out.

## The waits of a step today

For a class loss with one leaf of targets, in the order `Trainer::fit()` meets them:

| Wait | Where |
| --- | --- |
| The leaf is filled with the pattern of an unwritten element | `Train::mark_leaves_unwritten()` |
| The objective writes the leaf | `Train::Objective::feed()` |
| The leaf is read back and searched for the pattern | `Train::require_leaves_written()` |
| The inputs are copied by a graph of their own | `Train::feed_batch()` |
| The step runs | `Train::BatchStep::run()` |
| The loss is read back | `Train::Trainer::run_step()` |
| The logits are read back for the metrics | `Train::Objective::measure()` |

An optimizer adds no wait. `Optim::StepScalars` lies in pinned host memory, and every thread of an
update kernel reads the rate and the bias corrections from there, over the bus. SGD and MuSGD's
descent do not: a batch of slots copies its scalars to the device in a kernel of its own first.

## What they cost

Measured on 2026-12-29 on an RTX 3080 Ti under Windows, with a switch that put the leaves, the
inputs and the loss into pinned memory which the host wrote and read itself. It took out all but the
step's wait and that of the metrics, and it is not in the source. Release build, AdamW, 64 rows of
two features, microseconds a step, median of five runs. "One graph" is a step run as [one command
graph](../LAYERED_EXECUTION/README.md#a-step-as-one-command-graph).

| Units of the linear layers | Each task submitted | Five waits out | One graph | Five waits out |
| --- | ---: | ---: | ---: | ---: |
| 64 × 4, 4 | 410.9 | 343.0 | 185.5 | 113.5 |
| 256, 256, 128, 64, 4 | 426.5 | 364.4 | 219.7 | 159.4 |
| 1024 × 4, 4 | 669.2 | 612.0 | 457.5 | 391.5 |
| 512 × 12, 4 | 1205.0 | 1116.3 | 747.7 | 683.1 |

A step gets 57 to 89 us shorter, whatever its network: 39% of the smallest step and 9% of the
longest, as one graph. A convolutional step of tens of milliseconds would not show it. After ten
epochs the checkpoint was the same as without the switch, byte for byte, on all four networks.

With the step scalars in device memory the 26 update kernels of the last network took 296 us and not
372, and its step 657 and not 683. The switch sent the scalars with a wait of their own. On the
three smaller networks that wait cost more than it saved, so they have to travel with the rest.

## One wait

1. **In.** The trainer owns one block of pinned memory that holds the inputs, the extra inputs and
   the objective's leaves. The host marks, writes and checks the leaves there, with plain memory
   writes, while no step runs.
2. The step's first recorded task copies the block to the tensors the plan reads. Kernels then read
   device memory as they do today, however often they read a leaf.
3. **Out.** The step's last recorded task copies the loss and the outputs the objective measures to
   a second pinned block. The host reads both after the step's own wait.
4. **Scalars.** `StepScalars` keeps its interface and gets a copy in device memory, which the first
   task writes too. Every update task declares a read of it, so that it runs after the copy.
5. A large input keeps today's copy. The device reads it from the batch's own pinned tensor, and
   moving it into the block first would hold the host longer than the wait does. Where that turns
   has to be measured.

Points 1 to 3 change no public name. Point 4 changes one: `DeviceKernels::StepScalarView`, which the
update kernels take, holds two addresses and has to name the tensor they lie in. That needs the
owner's word. Without it the scalars stay where they are, and the phase saves what the table shows.

What must hold after it: `compile_count()` stays 1, nothing is allocated after the first step, a
feed that leaves an element unwritten still stops the run, and every optimizer trains the same bytes
as before.

## Not proposed

A ring of blocks would let the host write step n + 1 while step n runs, as graphics programs do with
their frames. The loss would then reach the spike guard, the monitor and the schedule one step late,
which changes what a run does.
