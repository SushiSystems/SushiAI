# Inspecting a model and a run

`sushiai inspect` answers two questions before a run starts: what a model holds, and what the
run of a training file will build and how many bytes it will hold. It runs on the host, with no
device, and trains nothing.

**Describes:** `applications/programs/source/inspect.cpp`,
`applications/programs/source/model_inspection.cpp`,
`applications/programs/source/training_inspection.cpp`

## A model

```bash
sa inspect model model.json
```

The program builds the model, traces it once over one sample and lists every parameter and
buffer with its kind, its shape, its element type and its scalars, followed by the totals of
each kind. No engine is created and no tensor is allocated, so the listing costs the same for a
model of a thousand scalars and for one of a billion.

```
sushiai inspect
----------------------------------------------------------------
Model      : model.json

  name      kind       shape                 type           scalars
  0.weight  parameter  [8, 6]                float32             48
  ...

parameters : 4 tensors, 92 scalars, 368 bytes
buffers    : 0 tensors, 0 scalars, 0 bytes
```

The numbers above show the layout; the names are the ones the model gives its records.

## A training file

```bash
sa inspect training train.json
sa inspect training train.json --budget-mib 8192
```

The program prepares the run as `sushiai train` prepares it: the data, the model, the
objective, the optimizer with its parameter groups, the average and the validation. It then
prints the header of the run, the table of the model, each output the model publishes, what the
fusion pass did, and the memory of the run.

```
graph      : 41 nodes, 37 behind fusion
fused      : 2 x gemm+bias
declined   : 1 x gemm+bias+relu: an intermediate is read from outside the graph, so it
             must reach memory

memory of the run:
  parameters        368 bytes
  buffers           0 bytes
  gradients         368 bytes
  optimizer state   736 bytes
  kept run state    0 bytes
  arena activation  2.00 KiB (2048 bytes) in 3 buffers, 4.00 KiB (4096 bytes) one by one
  total             3.44 KiB (3520 bytes)
```

The block above shows the layout and comes from no run; the program prints each `declined`
entry on one line.

| Line | Counts |
| --- | --- |
| `fused` | The chains of one fused form that became one node |
| `declined` | The chains one reason kept from one form, or from one operation when no form applied |
| `parameters`, `buffers` | The learnable and the running tensors of the model |
| `gradients` | One gradient a learnable tensor |
| `optimizer state` | The tensors the optimizer keeps between updates, such as the two moments of `adamw` |
| `kept run state` | The tensors of the other keepers of a checkpoint; the average of `ema` holds one copy of the weights here |
| `arena <lifetime>` | One arena of the step's memory plan: its bytes, the buffers packed into it, and what they would take one allocation each |

The total leaves three things out: the tensors a dataset holds, the inputs of one batch, and
the loss and the outputs a step keeps outside its arenas for whoever reads them.

## A budget

`--budget-mib <count>` states the mebibytes the run may hold. The report then ends with the
bytes the run is under or over the budget. For a run over its budget it lists what the file may
change, each only when it applies:

| Remedy | Listed when |
| --- | --- |
| A smaller batch with `"grad_accum_steps"` raised by the same factor | The step has arenas |
| `"precision": "fp16"` | The step has arenas and the file states no precision |
| `"rematerialise": "im2col"` | The file states `"off"` |
| An optimizer with one buffer a parameter, such as `"lion"` | The optimizer state exceeds the parameters |
| A run without `"ema"` | The file states `ema` and its average holds tensors |

## What a dry run reads and allocates

A dry run reads the model file and the data of the training file. It clears `"weights"`,
`"resume"` and `"metric_sinks"` in its copy of the file, so it reads neither the weights nor the
checkpoint of the run and opens no sink. It compiles no training step and runs none.

Three keys make it do more, since it builds what the run builds before its first step:

| Key | What the dry run does |
| --- | --- |
| `"teacher"` | Loads the weights of a frozen teacher and compiles its evaluation step; compiles one for an averaged teacher |
| `"validation"` | Compiles the evaluation step |
| `"quantization"` | Compiles the calibration step and runs it over up to `calibration.batches` batches on the host |

It allocates on the host what the run allocates on its device: the state, the gradients, the
optimizer state and the arenas. A run that needs more memory than the host has fails the dry
run with the allocation's own message.

A file with a `"cluster"` section is refused: a dry run measures one machine.
