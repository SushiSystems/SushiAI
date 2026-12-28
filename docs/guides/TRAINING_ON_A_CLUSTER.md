# Training on a cluster

A `cluster` section in a training file trains one model over several machines. Each machine
computes the gradients of its own rows of every batch, and the master adds them in replica order
and updates the weights. [Running models](RUNNING_MODELS.md) describes the rest of the file.

**Describes:** `modules/core/distribution/include/SushiAI/distribution/cluster_section.hpp`,
`applications/programs/source/sushiai_worker.cpp`, `applications/programs/source/cluster_training.cpp`

## What every machine holds

1. A distributed build of the same commit. Any other build refuses the section and names the flag
   that builds it:

   ```bash
   sa build --distributed
   ```

2. The training file, the model file it names and a copy of the dataset, at the paths the training
   file gives. A worker whose model, objective, data keys, seed or split differ serves another
   kernel, so the master treats its replica as absent.
3. The secret file the section names, the same bytes on every machine: between 32 bytes and 1 MiB.
   Make it once and copy it over a channel you trust. SushiRuntime's
   `applications/examples/README.md` has the PowerShell form of these lines:

   ```bash
   head -c 32 /dev/urandom > cluster.secret
   chmod 600 cluster.secret
   ```

## The section

```json
"cluster": {
    "listen": "0.0.0.0:7700",
    "secret_file": "cluster.secret",
    "replicas": [
        {"worker": "atlas", "rows": 32, "micro_batch": 32, "if_absent": "fail"},
        {"worker": "bravo", "rows": 32, "micro_batch": 16, "if_absent": "fail"}
    ]
}
```

Replica 0 is the master. The rows of all replicas sum to the `batch_size` of the data. A replica
runs its rows in micro-batches of `micro_batch` rows, so a machine with less memory states a smaller
one. The [module README](../../modules/core/distribution/README.md), section "The cluster section",
lists every key with its default and its limits.

## Starting a run

Start `sushiai_worker` on each other machine with the master's training file. `--name` is the
`worker` of its replica:

```bash
sushiai_worker train.json --master atlas:7700 --name bravo
```

The worker proves the secret with the section's `secret_file`; `--secret-file` names another path.
The other flags are those of SushiRuntime's worker, which its `DISTRIBUTED_GUIDE.md` describes. Then
start the master:

```bash
sushiai_train train.json
```

The two may start in either order. A worker dials for 60 seconds (`--connect-timeout-s`), and the
master waits until every worker the section names has attached.

The first step on a worker compiles the model's kernels for its device. On the CPU of a Ryzen 5
7600X a run of five epochs over a one-layer model took 2.3 seconds, and 1.2 seconds with the kernels
kept from an earlier start (median of four runs each). `SYCL_CACHE_PERSISTENT=1` in the worker's
environment keeps them on its disk; `sa run` sets it.

A worker outlives the run. When the master ends it says so; the worker logs that and dials the same
address again, so the next `sushiai_train` with this training file finds it waiting with its kernels
compiled. Ctrl+C stops it. A worker started with `--no-reconnect` serves one master and then ends
with exit code 0, or 5 when the master was lost.

## When a worker is missing, lost or slow

| Event | What the run does |
| --- | --- |
| A worker has not attached after `attach_timeout_ms` (60000, raised to the largest `wait_ms`) | Ends with `DeviceFailed` and names it when its replica is `fail`; goes on when the replica is `wait` or `local` |
| A replica's worker is absent at a step | `fail` ends the run, `wait` waits `wait_ms` for the worker and then runs the replica on the master, `local` runs it on the master at once |
| A step is out longer than `step_timeout_ms` (1800000) without a byte from the worker | The master takes the step back and sends it once more. After a second miss `fail` ends the run, and `wait` and `local` run the replica on the master |

A replica that ran on the master ran on other hardware, so the run is not repeatable from that step
on, and the master logs one warning with the replica and the step. A file that states `local` or
`wait` is refused unless it states version 3 or later and `"deterministic": false`; the refusal names
both keys.

## What a cluster run leaves out

The master writes `checkpoint` once, at the end of the run. `resume` goes on from it as on one
machine and restores the replay counter of the cluster run. The run refuses `checkpoint_every`,
`save_on_signal`, `grad_accum_steps` above 1, a `freeze` rule that thaws during the run, `multi_scale`, `sam`, `ema`, a schedule-free optimizer, `validation`,
`early_stopping`, `checkpoint_policy`, `spike_guard`, `metric_sinks`, and an `fp16` precision without
`"loss_scaling": false`. Each refusal names the key.
