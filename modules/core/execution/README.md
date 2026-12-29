# execution

## Owns

Two ports and their adapters, and the calls that run work and return a `Status`.

`StepTasks` is one recording of tasks that replays: its recorder, its task count, the refusal kept
while recording, the hooks that run before each replay, a label, `expect_many_replays()`, `seal()`
and `replay()`.
`ExecutionBackend` gives a caller the engine, a new `StepTasks` from `make_tasks()` and
`supports_fp64()`. `HostExecutionBackend` owns a host `SushiBLAS::Engine` and keeps the tasks of
each `StepTasks` in a `SushiBLAS::HostTaskSink`; a task that fails on replay is a `DeviceFailed`
naming its index and name. `RuntimeExecutionBackend` borrows a `SushiRuntime::Runtime` and an
engine built on it, records each `StepTasks` on a `SushiRuntime::Graph` with a
`SushiBLAS::LateCountHold` declared before it, and gives out its runtime through `RuntimeAccess`, the
port the regions, the cluster packs and the placement scope ask for; a host backend has none.
`RuntimeBackend` is the port that is both an `ExecutionBackend` and a `RuntimeAccess`; a class that needs the
engine and the runtime takes one `RuntimeBackend&`, so the two never name different objects, and
`RuntimeExecutionBackend` implements it. The two `StepTasks`
adapters are private to the sources of the backends. The caller that makes the engine picks the
backend; no class asks an engine its kind.

### How a step reaches the device

An owner that replays a recording many times calls `expect_many_replays()` before `seal()`;
`Graph::CompiledStep` does, and `record_and_run`, which replays once, does not. The host adapter
ignores the call. `RuntimeExecutionBackend` answers it as its `StepSubmission` says:

| `StepSubmission` | The runtime's graph |
| --- | --- |
| `CommandGraph`, `K_DEFAULT_STEP_SUBMISSION` | may replay (`SushiRuntime::Graph::allow_replay`): the runtime records the whole step once and launches it with one submission |
| `EachTask` | submits every task at every replay |

A step replays only when SushiRuntime can record every task of it; one task that it cannot record has
every task of the step submitted, on the chain or by the scheduler, and `RunReport::layer` says which
it was. A recording fixes the arguments of its kernels, so a value that changes from step to step
lives in memory a kernel reads, as `Optim`'s step scalars do. `Medium_DeterminismRun` trains with both
settings and compares the bytes.

`create_runtime` creates the runtime an engine is built on. `record_and_run(backend, record)` makes
tasks on the backend, calls the caller's recording with their `SushiBLAS::TaskRecorder` under the
Record guard, returns the refusal the recording kept, seals the tasks and replays them once. A
recording of no task runs nothing and succeeds. A failed recording leaves nothing behind, because
the tasks die with the call. Each call maps what SushiRuntime reports through `seam`.

## Depends on

`failure` and `seam`, public. It links `SushiBLAS::sushiblas` and `SushiRuntime::api` as public.

## Public entry points

Each header is named by its include path under `include/`.

| Header | Declares |
| --- | --- |
| `SushiAI/execution/step_tasks.hpp` | `StepTasks` |
| `SushiAI/execution/step_submission.hpp` | `StepSubmission`, `K_DEFAULT_STEP_SUBMISSION` |
| `SushiAI/execution/execution_backend.hpp` | `ExecutionBackend` |
| `SushiAI/execution/runtime_access.hpp` | `RuntimeAccess` |
| `SushiAI/execution/runtime_backend.hpp` | `RuntimeBackend` |
| `SushiAI/execution/host_execution_backend.hpp` | `HostExecutionBackend` |
| `SushiAI/execution/runtime_execution_backend.hpp` | `RuntimeExecutionBackend` |
| `SushiAI/execution/execution.hpp` | `Detail::create_runtime`, `Detail::record_and_run`, the alias `sr` |

## Designs

<!-- designs:begin -->
- [LAYERED_EXECUTION](../../../docs/design/LAYERED_EXECUTION/README.md): SushiAI's share of the stack's layered execution: it leaves SushiBLAS's engine graph and trains one model over the owner's five machines.
<!-- designs:end -->
