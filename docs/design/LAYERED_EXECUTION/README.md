# Layered execution

**Status:** Open — phases 6-11 to be verified

**About:** SushiAI's share of the stack's layered execution: it leaves SushiBLAS's engine graph and trains one model over the owner's five machines.
**Modules:** modules/core/execution, modules/core/distribution

## Problem

SushiAI's share of the stack's layered execution: it stops using SushiBLAS's engine graph, and
it trains one model over the owner's five machines through SushiRuntime's distributed layer,
with SushiBLAS carrying the tensor side. This document also holds the programme's backlog entry,
since SushiAI is the repository whose run needs every other share.

## Solution

Made on 2026-10-19.

| Subject | Ruling |
| --- | --- |
| Route | The run goes through SushiRuntime's distributed API, and SushiBLAS is the library that carries it |
| Grain | SushiBLAS does not offload its operations one at a time |
| Machines | Five, with devices of different kinds holding 6 to 12 GB each, running Linux and Windows |
| Network | 1 Gbps |
| The layer on the machines | SushiRuntime's distributed layer has run on them |
| Dataset | Every machine holds its own copy, for now |
| Repeatability | A run repeats bit for bit on the same hardware |
| Gradient types | The exchange works for every data type |
| New parts | SushiBLAS's `modules/engine/cluster/` and `ordered_sum()`, SushiAI's `modules/core/distribution/`, the program `sushiai_worker`, the options `SB_ENABLE_DISTRIBUTED` and `SA_ENABLE_DISTRIBUTED` |
| Placement | Written as placement rules the runtime evaluates, never as a policy class in SushiAI |
| SushiBLAS's engine | Keeps no graph; SushiAI records only on graphs it owns |
| First run | YOLOv3-tiny on the five machines |
| Order | SushiRuntime's share first, SushiBLAS's second, SushiAI's third |

The owner selected inline execution for phases 10 and 11 on 2026-12-19 and delegated their design to
the engineer (see [LOW_BANDWIDTH_SCALING.md](LOW_BANDWIDTH_SCALING.md)). This topic owns
`modules/core/execution` and `modules/core/distribution`. The programs, `sushiai_worker` among them,
are `applications/programs`, which [TRAINING_ENGINE](../TRAINING_ENGINE/README.md) owns; a change to
the cluster section of the training program keeps this topic's rules.

## Literature review

Douillard et al. (2023), DiLoCo: local steps between synchronisations; Karimireddy et al. (2019),
error feedback for compressed gradients.

## Design

### The shares of the stack

Each repository of the stack holds its own share in a document of this name:

| Repository | Its share |
| --- | --- |
| SushiRuntime | Placement class and key, scopes, topology, placement rules, the distributed layer's needs (its phases 1 to 14) |
| SushiBLAS | An engine without its own graph, the per-index seam, two general operations, the cluster module (its phases 1 to 13) |
| SushiAI | This document (phases 1 to 11) |
| SushiEngine | Two lanes behind one contract: SushiRuntime and SushiBLAS, or the engine's native runtime and BLAS; placement scopes; physics islands on several machines in the runtime lane (E1 to E17) |

### Roles

| Layer | Role in a training run |
| --- | --- |
| SushiRuntime | Holds the graphs and the memory, decides where each node runs by the rules it was given, moves the bytes between machines |
| SushiBLAS | Computes every operation of the step, packs tensors into flat buffers and adds the replicas' gradients in a fixed order |
| SushiAI | Owns the compiled step, splits the batch into replicas, records the exchange around the optimizer, and turns its training spec into placement rules |
| The person running it | Writes the training spec: which machine runs which replica, and any rule of their own |

### What the distributed layer is today

Every fact below was read from SushiRuntime's source on 2026-10-19.

- **A star around one master.** A master is a runtime with a `Cluster` attached; a worker is a
  process that has registered kernels by name
  (`sushiruntime/modules/extension/distributed/README.md`, "cluster.hpp"). There is no
  connection between two workers.
- **Task offload, not collectives.** A node of the master's graph leaves the machine when it
  carries a nonzero `OperationID`, an alive worker advertises that operation, every buffer it
  touches is shared and it writes no buffer twice
  (`offload_coordination/source/offload_dispatcher.cpp`, `place_fixed()`). No all-reduce,
  broadcast, gather or barrier across machines exists in the tree.
- **The master owns every shared byte.** A worker pulls each input from the master at the
  handle's version and streams each output back into the master's buffer.
- **A worker keeps what it pulled.** `WorkerBufferCache` holds buffers under a byte budget and
  asks only for a version it does not hold.
- **Host-addressable memory only.** `Cluster::share()` stops the process for a device-resident
  handle. SushiAI's `reserve_storage()` allocates `Residency::Device` for a tensor kernels address
  (`modules/core/allocation/source/allocation.cpp`), so a tensor of a step crosses only through a
  `TensorPack`, pinned `Residency::Host` memory its gather and scatter copy into and out of.
- **A kernel is a function on a queue.** A registered kernel is
  `sycl::event(sycl::queue&, span<const BufferView> inputs, span<const BufferView> outputs,
  const NodeOptions&)`, and `NodeOptions` carries up to 8 `u64` parameters.
- **Every task has a local fallback.** A task no worker takes, or one taken back after a lost
  worker or the 30 s `task_deadline`, runs on the master.
- **Nothing is measured** (sushiruntime RW-21, RW-22).

What the runtime adds for this run (placement rules that pin a class and key to a named worker,
worker labels, a per-rule deadline, the two probes) is SushiRuntime's `LAYERED_EXECUTION.md`.
Every replica's rule states a deadline of its own, the section's `step_timeout_ms`, 30 minutes when
absent: a step of a large model outlasts the 30 s on a slow worker, and a worker's first step
compiles the model's kernels as well.

### One step on five machines

```
                         master (replica 0)
            ┌───────────────────────────────────────────┐
            │ parameter pack ──► 5 replica tasks         │
            │                     │  ▲                   │
            │      ordered_sum ◄──┘  │ gradient packs    │
            │          │             │                   │
            │      optimizer ──► parameter pack (v+1)    │
            └──────┬──────▲──────────────────────────────┘
       parameters  │      │  gradients        (1 Gbps, one link)
          ┌────────┼──────┼────────┬─────────────────┐
          ▼        ▼      │        ▼                 ▼
     replica 1  replica 2 │   replica 3          replica 4
     (worker)   (worker)  │   (worker)           (worker)
     own dataset copy, own device, forward + backward on its rows
```

The master is one of the five machines and trains a part of the batch itself.

1. **Publish.** The parameters sit in one flat shared buffer on the master, the parameter pack.
   The optimizer's last task writes it, which raises its version.
2. **Dispatch.** The master's step records one replica task per replica inside the placement
   scope `sushiai.replica` with the replica's index as key. Its `NodeOptions` parameters are the
   replica index, the replica count, the run index and the seed, and its second input is the
   position pack that holds the epoch, the batch index and the step counted across epochs. The
   rules the training spec produced send replica `k` to the worker named for it; one whose worker
   is lost runs on the master through the same kernel, or waits, as the spec says.
3. **Replica work.** A replica pulls the parameter pack once per step (the cache holds it until
   the version moves), unpacks it into its own model state, reads its rows from its own copy of
   the dataset, runs its micro-batches through the compiled forward and backward step,
   accumulating their gradients, and packs its gradients, its loss and its batch statistics into
   its output.
4. **Sum.** The master adds the gradient packs in replica order, each scaled by its share of the
   batch's rows. The order is fixed by the graph's edges, never by arrival.
5. **Update.** The loss scaler's screen, the gradient clip and the optimizer run on the master on
   the summed gradients, through the `Optimizer` they run through today. Batch statistics are
   summed with the same weights and blended by `BufferUpdateRecorder`.

The batch never crosses the network. The epoch permutation and the augmentation are already
functions of the seed, the epoch and the index
(`modules/core/data/include/SushiAI/data/epoch_permutation.hpp`, `docs/design/DATASETS/README.md`), so
every machine finds its own rows.

#### Devices of different sizes

The five devices hold 6 to 12 GB and run at different speeds. The cluster section of the training
spec gives each replica two numbers: its rows per step `r_k` and its micro-batch `m_k`, with `m_k`
dividing `r_k`. A 6 GB device takes a smaller micro-batch and more of them; a faster device takes
more rows. The global batch is `B = Σ r_k`, and the sum weights replica `k` by `r_k / B`, so the
update is the one a single machine would make over all `B` rows, whatever the split. Phase 8 measures
each machine's rows per second and sets `r_k` from it.

#### What the link carries

With 4 workers and `P` bytes of gradients, the master sends `4P` and receives `4P` per step over
its one 1 Gbps link. The table is arithmetic at line rate (117 MB/s of payload), not a
measurement; the runtime's phase 13 and this document's phase 8 replace it with measured numbers.

| Model | Parameters | `P` in float32 | Each direction |
| --- | --- | --- | --- |
| YOLOv3-tiny | 8.9 M | 35 MB | 1.2 s |
| Language model, reference scale | 10.7 M | 43 MB | 1.5 s |
| YOLOv4 | 64 M | 256 MB | 8.8 s |
| GPT-2 small | 124 M | 496 MB | 17 s |

At 1 Gbps the exchange is the cost to beat. Three things lower it:

1. **More rows per exchange.** The micro-batches of step 3 let a replica take many rows for one
   exchange.
2. **Gradients in their own type.** A model whose gradients are `Half` sends half the bytes.
3. **Worker-to-worker links.** A ring all-reduce would cut each machine's traffic to `1.6P` per
   direction and spread it over five links. It needs links the layer does not have; the
   runtime's phase 14 holds it, and it is designed only if phase 8 measures the master's link as the bound.

Whether five machines beat the fastest one alone is not known until phase 8. A YOLOv3-tiny step on one
device has not been timed on the GPU; if it takes well under the 1.2 s above, the exchange
dominates and only the three items above can change the answer.

#### Data types

A pack holds tensors of any of SushiBLAS's eight types (`Half`, `Float32`, `Float64`,
`Complex32`, `Complex64`, `Int32`, `Int64`, `UInt32`); the exchange sums the seven that
`ordered_sum()` takes and refuses a `UInt32` result, a count type nothing computes on. It groups them into one contiguous segment per
type, and a gradient crosses the network in its tensor's own type. `ordered_sum()` accumulates
`Half` in `Float32` and rounds once after the last input; the other floating and complex types
accumulate in their own type; integers add exactly, wrap, and refuse a weight other than 1.

#### Faults

A worker lost mid-step has its replica task returned to the master. Under `local` the master runs it
at once, under `wait` once the rule's bound has passed, and `fail` ends the run. A worker whose model
differs from the master's cannot take a replica task: the replica kernel's operation name carries the
fingerprint of the model and its pack layouts (`sushiai.replica:<fingerprint>`), so its
`OperationID` differs and the master never sees it advertised.

#### Repeatability

A run repeats bit for bit on the same hardware when replica `k` runs on the same machine every
run and the sum's order is fixed:

- the spec names a worker per replica, and the rules it produces pin `sushiai.replica` key `k`
  to that worker;
- every replica's seeded draws take the seed, the replica index and the run index;
- `ordered_sum()` adds in replica order and its kernel writes the order down.

A rule with `if_absent = local`, or `wait` once its bound has passed, lets a lost worker's replica
run on the master, which is other hardware, so from that step the run is not repeatable and the
master logs one WARN naming the replica and the step. A spec that must repeat writes `fail`:
`read_training_cluster` refuses the other two while the file's `deterministic` is true. It refuses
`wait` when the file is read, because a cluster run writes its checkpoint only at its end and a run
ended at the step whose wait ran out would lose every step before it. Against a single-machine run
over the whole batch the result is equal within a tolerance, never bitwise.

#### Machines on two operating systems

The frames of the layer are little-endian with fixed-width fields
(`sushiruntime/modules/extension/distributed/README.md`, "Protocol versions"), and every device
of the five is little-endian. A layout's fingerprint includes the size of each type, so two
builds that disagreed on one would refuse each other instead of exchanging wrong bytes.
`sushiai_worker` builds on both systems.

### SushiBLAS

SushiBLAS's share is its own `LAYERED_EXECUTION.md`. What this run takes from it: `TensorPack`,
`ClusterBinding`, `record_remote()` and `bind_views()` in `modules/engine/cluster/`, and
`ElementwiseOps::ordered_sum()` (its phases 11 and 12); and an `Engine` without a graph (its phase 5), which
this document's phase 1 prepares.

### SushiAI

```
sushiai/
    modules/core/distribution/              built only when SA_ENABLE_DISTRIBUTED is on
        CMakeLists.txt
        README.md
        include/SushiAI/distribution/
            replica_plan.hpp                ReplicaPlan
            replica_draws.hpp               ReplicaDraws: the seed of a replica's draws
            replica_task.hpp                ReplicaTask: the replica node's four parameters
            replica_position.hpp            ReplicaPosition: the epoch and batch a step serves
            gradient_exchange.hpp           GradientExchange
            parameter_publish.hpp           ParameterPublish
            replica_model.hpp               ReplicaModel: the model a step runs, behind an interface
            replica_step.hpp                ReplicaStep
            replica_kernel.hpp              ReplicaKernel
            cluster_section.hpp             ClusterSection
        source/
            one .cpp per header
    applications/programs/source/
        sushiai_worker.cpp                  the worker program
    tests/core/distribution/                two replicas on InProcessFabric
```

| Brick | Does one thing | Runs on |
| --- | --- | --- |
| `ReplicaPlan` | From the spec and the batch index, says which rows replica `k` takes, in which micro-batches, with which weight | every machine |
| `ReplicaStep` | Owns a compiled forward and backward step with no optimizer, the replica's model state and its accumulated gradients | every machine |
| `ReplicaKernel` | The registered kernel: unpacks parameters, asks `ReplicaPlan` for its rows, runs `ReplicaStep` once per micro-batch, packs the result. It composes the three and decides nothing itself | every machine |
| `GradientExchange` | A `Graph::StepRecorder` that records the replica tasks inside the `sushiai.replica` scope, records the ordered sum and unpacks it into the gradient tensors the optimizer reads | master |
| `ParameterPublish` | A `Graph::StepRecorder` that packs the parameters after the optimizer | master |
| `ClusterSection` | Reads and checks the spec's cluster section (listen address, secret file, and per replica a worker name, rows and micro-batch, and what to do when its worker is absent) and turns it into the runtime's `PlacementRules` | master and worker |

`TrainingStep` gains no knowledge of machines: it takes `GradientExchange` before the optimizer
and `ParameterPublish` after it, through the recorder list it already has. `Trainer` is
unchanged. The `train` program builds the bricks when the spec has a cluster section, and
`sushiai_worker` loads the same model file and spec, builds `ReplicaStep` and `ReplicaKernel`,
and serves through `WorkerAgent`. `sa build --distributed` sets the three options.

#### What phase 3 settled

`ReplicaStep` runs its compiled step on a `Runtime` of its own (one scheduler thread, floating
workers), because SushiRuntime refuses a graph run of the runtime a registered kernel runs in
(its phase 11). It reads the model only through `ReplicaModel`, since `TrainingGraph` and `ModelState`
live in the layers tier above `core`; the worker program implements it (phase 5). The replica node's
parameters are, in order, the replica index, the replica count, the run index and the seed; the
epoch and the batch travel in a position pack, the node's second input, because a compiled step
replays its nodes' parameters as they were recorded and the position changes every step. The result pack holds the gradients in parameter order, the loss, then
the batch statistics. The kernel's fingerprint folds the model's own fingerprint with the
parameter and result layouts. Gradients over several micro-batches are averaged on the host, in
micro-batch order, since the pack and the gradients live in two runtimes' contexts; one
micro-batch is copied byte for byte.

#### What phase 4 settled

`GradientExchange` and `ParameterPublish` are `StepRecorder`s that `TrainingStep` takes as
`before_update` and `after_update`, around the optimizer. A step recorder records through one
`Graph::StepRecording`, which hands out both the SushiBLAS `TaskRecorder` and the SushiRuntime
`Recorder` of the graph, so the exchange opens placement scopes and records remote tasks without
an interface any recorder refuses. Integer gradients and statistics sum with weight 1, the only
weight `ordered_sum()` takes for integers, so their totals are exact; floating ones take
`r_k / B`. The epoch and batch come from a replay counter that resume sets (phase 5).

#### SOLID

| Principle | How the design holds it | Where it is weakest |
| --- | --- | --- |
| One responsibility | Each brick does one thing; `ReplicaKernel` composes three bricks and owns no rule | `ReplicaStep` owns both the compiled step and the accumulated gradients; they share one lifetime, so they stay one class |
| Open to extension | Placement is data, so a new arrangement of machines is a new spec, not code; a ring all-reduce replaces `GradientExchange` behind the same `StepRecorder` interface | |
| Substitution | `GradientExchange` and `ParameterPublish` are `StepRecorder`s like the optimizer | |
| Narrow interfaces | SushiAI sees `TensorPack`, `record_remote()` and `bind_views()`, never a raw `BufferView` address or a frame; `ClusterBinding` exposes only what the bricks use | |
| Depend on abstractions | SushiAI depends on SushiBLAS's module and the runtime's public rule model; no layer reaches `Internal::` | |
| Dependencies | The three options keep the distributed layer out of every build that does not ask for it | |

### A step as one command graph

On 2026-12-28 the owner ruled that a step replays by default, with a switch that turns it off, once
a run with replay trains the same bytes as a run without. `Medium_DeterminismRun` makes that
comparison, and it passed on 2026-12-29 on an RTX 3080 Ti under Windows. `K_DEFAULT_STEP_SUBMISSION`
is therefore `CommandGraph`, and the `replay` key of a training file is true without a value.

`StepTasks::expect_many_replays()` carries what the owner of a recording knows, and `StepSubmission`
what the maker of the backend wants. The adapter over the runtime alone turns the two into
`SushiRuntime::Graph::allow_replay`. `record_and_run`, which replays once, announces nothing. The
eager graph may run as a chain, and so replay, under the same setting, and the scheduler runs it
otherwise. A training file states the switch as `replay`, and the replicas of a cluster run follow it.

A step replays whole or not at all: with one task that SushiRuntime cannot record, every task of the
step is submitted, on the chain or by the scheduler. SushiRuntime records a kernel whose arguments
and range are fixed, as SushiBLAS's `for_each` is, and a task body that promises the same work at
every run (`NodeOptions::submits_fixed_work`). SushiBLAS makes that promise for its matrix products,
except one large enough to run as resident groups, and not for its triangular solves, `sptrsv` and
the FFT.

**By hand, 2026-12-29.** `sushiai_train` made the same comparison on whole training files, built for
release over SushiRuntime 0.13.0 and SushiBLAS 0.7.1 as they stood before their tags, on the same GPU.
Two epochs of 64 steps leave the same checkpoint with the switch on and off, byte for byte, for eight
optimizer types and for Muon on the matrices with AdamW on the rest. So do ten epochs of AdamW on the
four networks of linear layers below, and twelve on the three image networks, which ran over the two
releases on 1,024 generated images of 28 × 28. The profiler kept 150 steps of each of their runs: all
of them launched one recording with the switch on, and none did with it off. Microseconds a step of 64
rows, median of five runs (lowest–highest):

| Network, with the units of its linear layers | Learnable scalars | Each task submitted | One command graph |
| --- | ---: | ---: | ---: |
| 64 × 4, 4 | 13,188 | 410.9 (406.4–416.0) | 185.5 (183.8–187.0) |
| 256, 256, 128, 64, 4 | 108,996 | 426.5 (421.2–432.3) | 219.7 (216.2–223.4) |
| 1024 × 4, 4 | 3,160,068 | 669.2 (665.3–673.5) | 457.5 (452.9–460.5) |
| 512 × 12, 4 | 2,894,852 | 1205.0 (1204.2–1209.1) | 747.7 (744.5–750.0) |
| `mnist_cnn` of the examples | 9,098 | 595.7 (589.9–605.6) | 395.4 (394.0–397.3) |
| Six `convnext_block`s of 48 channels | 128,794 | 3997.4 (3944.3–4012.6) | 2436.5 (2424.8–2442.7) |
| Six `vit_block`s of 64 channels | 302,538 | 12489.1 (12392.1–12540.5) | 5649.8 (5603.1–5677.3) |

Over the nine choices of optimizer the second network's step is 1.87 to 3.14 times as fast.

### Out of this document

- **Per-operation offload.** Ruled out by the owner on 2026-10-19.
- **Expert parallelism.** Mixture of experts in `LANGUAGE.md` phase 7 runs every expert on every
  token on one machine; under this design each replica holds all of it.
- **Model and pipeline parallelism.** A model whose replica does not fit the smallest device,
  6 GB, at a micro-batch of one row is not covered.
- **A dataset that lives on one machine.** Every machine holds a copy for now.

### Set aside

| Feature | Why it is not planned |
| --- | --- |
| Streaming DiLoCo | Spreads the burst of one synchronisation; DiLoCo alone removes most of the traffic |
| Low-rank, sparse and momentum compression (PowerSGD, top-k, DeMo, Dion) | Reductions beyond 16-bit and 8-bit blocks matter for models far larger than these |
| ZeRO-1 optimizer sharding | Waits on collectives SushiRuntime has not got, to shrink state that fits one device |

## Phases

Hierarchy first. Each task has one acceptance criterion and one build; the manual pages a task
makes false change in its own commit.

| Id | Phase | State |
| --- | --- | --- |
| 1 | SushiAI records only on graphs it owns: `run_recorded()` and `discard_recorded()` of `modules/core/execution` replaced, the checkpoint savers and the tests that used the engine's graph moved. Files: `modules/core/execution`, `modules/layers/io`, `tests/`. Waits on: nothing. Done when: No SushiAI file calls `Engine::execute()`, `discard_recorded()` or `Engine::recorder()`, and the suites pass | verified |
| 2 | `ReplicaPlan` and `ClusterSection`, the spec's cluster section turned into placement rules. Files: `modules/core/distribution/`. Waits on: `sushiruntime` LAYERED_EXECUTION phase 4. Done when: A test turns a five-replica section into rows, micro-batches, weights and rules, and refuses a micro-batch that does not divide its rows | verified |
| 3 | `ReplicaStep` and `ReplicaKernel`. Files: `modules/core/distribution/`. Waits on: phase 2, `sushiblas` LAYERED_EXECUTION phase 12, `sushiruntime` LAYERED_EXECUTION phase 11. Done when: One replica on `InProcessFabric` returns the gradients of a single-machine step over the same rows, bit for bit | verified |
| 4 | `GradientExchange` and `ParameterPublish` in `TrainingStep`'s recorder list. Files: `modules/core/distribution/`, `modules/layers/train/`. Waits on: phase 3, `sushiblas` LAYERED_EXECUTION phase 11, `sushiruntime` LAYERED_EXECUTION phases 10 and 12. Done when: Two replicas on `InProcessFabric` give summed gradients equal to one step over the whole batch within the test's tolerance, two pinned runs equal each other bit for bit, and a pack of every type crosses | verified |
| 5 | `sushiai_worker` and the `train` program's cluster section; `sa build --distributed`. Files: `applications/programs/`, `cli/`. Waits on: phase 4. Done when: Both programs build and a two-process run on one machine trains one step from a spec | verified |
| 6 | Two machines, one Linux and one Windows. Files: `docs/guides/`. Waits on: phase 5. Done when: A YOLOv3-tiny step runs across the two and the guide page shows how | planned |
| 7 | Five machines, YOLOv3-tiny. Files: `docs/guides/`, this document. Waits on: phase 6, `sushiruntime` LAYERED_EXECUTION phase 13. Done when: The step time on five machines and on the fastest one alone are measured, with the link's time separated out, and `r_k` set from each machine's rows per second | planned |
| 8 | Decide on worker-to-worker links. Files: this document. Waits on: phase 7. Done when: The measurements of phase 7 are written here, and the runtime's phase 14 is either opened or withdrawn | planned |
| 9 | Work sharing through the engine: the work_sharing key of a training file goes to Engine::set_work_sharing, and the row split device_split is withdrawn. Done when: a version 6 file with time sets the engine to Time, and a shared step reaches the unshared loss on two devices. | built |
| 10 | DiLoCo: local optimizer steps between synchronisations, the ordered outer pseudo-gradient average and outer Nesterov momentum over the master-star transport. Waits on: 7, when its measurements show the link bounds the step. Done when: two replicas on `InProcessFabric` run 16 inner steps per synchronisation deterministically with 16 times fewer wire bytes | planned |
| 11 | `CompressedGradientExchange` behind `StepRecorder` with error feedback, in its dense forms `fp16` and `int8_block`. Waits on: 7, as 10 does. Done when: each converges on a parity fixture and its wire bytes are a half and about a quarter of float32's | planned |
| 12 | A compiled step as one command graph: StepSubmission on RuntimeExecutionBackend, StepTasks::expect_many_replays(), the replay key of a version 8 training file and the eager graph (B-264). Files: modules/core/execution, modules/core/eager, modules/core/config, applications/programs. Done when: two epochs with each optimizer train the same bytes with the switch on and off, and the step reports ExecutionLayer::Replay on a CUDA GPU | verified |

Phase 1 has no dependency and can land first; SushiBLAS's phase 5 waits on it. Phases 10 and 11
are specified in [LOW_BANDWIDTH_SCALING.md](LOW_BANDWIDTH_SCALING.md) (inline execution).

### Work

<!-- work:begin -->
- [2026_10_24_LAYERED_EXECUTION](../../agent/2026_10_24_LAYERED_EXECUTION/PLAN.md): 1, 2, 3, 4, 5, 6, 7, 8
<!-- work:end -->

## Open questions

None.
