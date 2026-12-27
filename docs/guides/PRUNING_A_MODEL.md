# Pruning a model

**Describes:** `applications/programs/source/pruning_run.cpp`,
`modules/layers/train/source/channel_group.cpp`,
`modules/layers/train/source/pruned_state.cpp`

`sushiai prune` removes whole channels from a trained model and writes a narrower model file with
the weights it keeps. The smaller model trains, runs and exports like any other.

```
sa prune model.json run.sushi --sparsity 0.5 --output pruned
```

In the folder `pruned`, `model.json` states the new "units" and "filters" and `weights.sushi` holds
the kept slices. The program prints what each chain keeps.

## Which channels can go

A chain starts at a `linear` or ungrouped `conv2d` row and ends at the next such row, with only
channel keeping rows between: activations, `dropout`, `batchnorm2d`, the pooling rows,
`global_avgpool` and `flatten`. Every row on the chain has one reader. The producer loses the
channels, the batch norms between lose the same ones and the consumer loses the matching inputs;
after `flatten` it loses each dropped channel once per spatial position.

A row keeps its width when the model publishes it, when two rows read it, or when a row that
mixes channels reads it, such as `add`, `concat`, a grouped convolution or an attention block.
Attention heads are not pruned.

## How channels are ranked

Without a training file a channel scores the Euclidean norm of its producer's weights. With
`--training train.json` it scores the Taylor estimate |sum of w dL/dw| over the first
`--batches` batches of the file's data, 8 by default (Molchanov et al.). The ranking takes the
file's `data`, `objective`, `teacher`, `fusion` and `rematerialise`, and runs on the runtime the
file asks for. Every other key keeps its default, so it runs in float32 with no layer frozen, no
adapter and no quantisation.

`--sparsity 0.5` drops half of each chain's channels, rounded, and keeps at least one.

## Recovering the accuracy

Train the pruned model with the original as its teacher. A training file in the folder `pruned`
states, beside the data, optimizer and epochs of the first run:

```json
{
  "sushiai_train": 7,
  "model": "model.json",
  "weights": "weights.sushi",
  "objective": {"type": "distillation"},
  "teacher": {"model": "teacher.json", "weights": "teacher.sushi"}
}
```

Here `teacher.json` and `teacher.sushi` are the original model and its weights.
[`DISTILLING_A_MODEL.md`](DISTILLING_A_MODEL.md) says what the teacher fills and how to keep the
labels in the loss.

## Pruning in stages

`--stage k --stages n` drops the share of stage k of the cubic schedule of Zhu and Gupta,
s (1 - (1 - k/n)^3) over n stages. Run prune, train, then prune the trained result with the next
stage; after stage n each chain has lost the share `--sparsity` states, up to rounding.
