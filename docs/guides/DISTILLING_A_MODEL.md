# Distilling a model

A training file of version 7 can name a teacher. The teacher runs over every training batch, and
what it publishes joins the batch under named roles, which the objective reads.

**Describes:** `modules/layers/train/include/SushiAI/train/teacher_dataset.hpp`,
`modules/layers/train/include/SushiAI/train/distillation_objective.hpp`

## A frozen teacher

```json
"teacher": {"model": "teacher.model.json", "weights": "teacher.safetensors"},
"objective": {"type": "sum", "terms": [
    {"type": "cross_entropy"},
    {"type": "distillation", "temperature": 4.0}
]}
```

The teacher reads the inputs the student reads, so both models state the same input shape. Without
`outputs`, its only output fills `teacher_logits`, which `distillation` reads. The `loss` of
`distillation` is `forward_kl` (the default), `reverse_kl` or `gjs`, and `pi` weighs the teacher
in the `gjs` mixture. Each of the three is scaled by `temperature` squared.

## Features

A teacher output fills any role, and `mean_squared_error` reads it:

```json
"teacher": {"model": "teacher.model.json", "weights": "teacher.safetensors",
            "outputs": {"teacher_logits": "logits", "teacher_features": "pooled"}},
"objective": {"type": "sum", "terms": [
    {"type": "distillation"},
    {"type": "mean_squared_error", "output": "projected", "target": "teacher_features"}
]}
```

Both outputs of this pair are flat `[N, D]` vectors. When the widths differ, a `linear` row in the
student publishes `projected` at the teacher's width, and its weights are trained with the model.

## An averaged teacher and two views

`"teacher": {"averaged": true}` with `"ema"` teaches the model from its own averaged weights. To
give the teacher a weak view and the student a strong one, the data block states:

```json
"batch_transforms": {"type": "teacher_view", "student": {"type": "random_erasing"}}
```

The teacher reads `teacher_inputs`, the batch before the student's transform.

## Limits

- The teacher runs on the thread that reads the batch, once for every training and validation
  batch.
- A replica or cluster run cannot use an averaged teacher; a frozen one works.
- No detection objective reads a teacher's role, so a detection run, and with it `multi_scale`,
  learns nothing from one.
