# Finding a learning rate

`sushiai lr-find` trains a model for a few updates while the learning rate climbs, prints the
loss at each rate and suggests a rate for the run. It reads the training file `sushiai train`
reads and writes no file.

**Describes:** `applications/programs/source/lr_find.cpp`,
`applications/programs/source/rate_find_program.cpp`,
`modules/layers/train/include/SushiAI/train/lr_finder.hpp`

## Running it

```bash
sa lr-find train.json
sa lr-find train.json --min-rate 1e-6 --max-rate 1 --steps 200
```

| Flag | Default | Sets |
| --- | --- | --- |
| `--min-rate` | `1e-7` | The rate of the first update |
| `--max-rate` | `10` | The rate of the last update |
| `--steps` | `100` | The updates the sweep takes at most, two or more |
| `--smoothing` | `0.98` | The weight the smoothed loss keeps per update, in [0, 1) |
| `--stop-factor` | `4` | The sweep ends once the smoothed loss passes this many times its lowest value |

Update `i` of `n` runs at `min_rate * (max_rate / min_rate)^(i / (n - 1))`, so the rate grows by
the same factor from one update to the next. The batches are read in the order of the data, and
the first one follows the last when the sweep is longer than an epoch. A file with
`"grad_accum_steps"` above 1 takes that many batches per update, as its training does, and the
loss of the update is their mean.

## What it prints

```
sushiai lr-find
----------------------------------------------------------------
Config     : train.json
Model      : model.json (1234 learnable scalars)
Weights    : initialised
Objective  : cross_entropy
Data       : rings (2 x 8)
Optimizer  : adamw
Update     : every batch
Sweep      : 100 steps from 1e-07 to 10

  step          rate          loss      smoothed
     1    1.0000e-07      1.386294      1.386294
     2    1.2045e-07      1.386290      1.386292
   ...

ended early after 83 of 100 steps

steepest fall : rate 0.0031
lowest loss   : rate 0.052
suggested     : "learning_rate": 0.0031

compiles: 1
```

The numbers above show the layout and come from no run.

The smoothed loss is an exponential average of the losses, divided by `1 - smoothing^k` after
`k` updates so that the first value is the first loss. The sweep ends early at a loss that is
not finite, and behind the update whose smoothed loss passes `--stop-factor` times the lowest
smoothed loss so far. A lowest loss of zero or below ends nothing.

## Reading the suggestion

The steepest fall is the rate at which the smoothed loss dropped most per unit of the logarithm
of the rate, among the updates up to the lowest loss. The suggested `"learning_rate"` is that
rate, or a tenth of the rate of the lowest loss when the tenth is smaller. A rate near the lowest
loss is already too large: the loss stops falling there because the updates overshoot.

When the smoothed loss never falls below its first value the program prints `no rate suggested`
with the reason. Start the sweep at a lower `--min-rate`, or check that the model learns at all.

For a `composite` optimizer the rate swept is the common factor of its parts. Each part keeps
its own `"learning_rate"` times that factor, so the suggestion is a factor as well.

## What the sweep starts from and what it leaves out

The model, the data, the objective, the optimizer, the precision and the seed are built as
`sushiai train` builds them, and so are the parameter groups without the `warmup_initial_lr` of
their rules. The sweep starts from the `"weights"` of the file
or from initialised weights. A file with `"resume"` starts from the model state of that
checkpoint with a fresh optimizer: the moments and the step count of the saved run are not
loaded.

These keys are read and then left out, so the program opens and writes nothing:
`"checkpoint"`, `"checkpoint_every"`, `"adapter_checkpoint"`, `"averaged_weights"`, `"ema"`,
`"warmup"`, `"validation"`, `"early_stopping"`, `"checkpoint_policy"`, `"spike_guard"`,
`"metric_sinks"` and `"save_on_signal"`. The `"schedule"` of the file is checked and not applied: the sweep sets
every rate itself.

Three files are refused: one with a `"cluster"` section, one with an averaged `"teacher"`, which
reads the `"ema"` the sweep leaves out, and one whose objective trains through a step of its own,
which the detection objectives of the vision module do.

## From C++

`Train::LRFinder` runs the same sweep over any `Train::SweepStep` and restores the weights, the
run state of the optimizer and of other keepers, and the rate, so training can go on in the same
process. [`modules/layers/train/README.md`](../../modules/layers/train/README.md) describes the
units under "The range test of a learning rate".
