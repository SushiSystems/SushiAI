# tests/core/optim/test_weight_ema_section.cpp


Suites: `Small_WeightEMASection`, `Small_WeightEMASectionRefusal`.

Tests `Optim::read_ema_section` of `weight_ema_section.hpp` over values parsed from JSON text, on
the host alone.

## section_from, RefusedRow

`section_from` parses a JSON text as the `ema` value of a training file. A `RefusedRow` names a
value the reader refuses and a word of the refusal.

## ANullValueKeepsNoAverage

A null value, which is what a file without the key holds, reads as no options.

## AnEmptyObjectKeepsTheDefaultAverage

`{}` reads as the defaults of `EMAOptions`: a decay of 0.9999, a `warmup_tau` of 2000,
`update_every` 1, no uniform mean and a start of 0.

## AnObjectFillsEveryOption

An object that states all five keys fills the five options, each from the key of its name.

## IsRefusedNamingTheMember

One row per refused value, each `InvalidDescription`: a number in place of the object, the key
`eval_with_ema`, a decay of 2, a decay that is text, an `update_every` of -1 and of 0, a
`swa_start_step` of 1.5, a `swa_mode` of 1, and the key `checkpoint`: the file of the averaged
weights is the `averaged_weights` key of the training file, which `core/config` reads.
