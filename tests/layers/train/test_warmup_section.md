# tests/layers/train/test_warmup_section.cpp


Suites: `Small_WarmupSection`, `Small_WarmupSectionRefusal`.

Tests `read_warmup_section`, `warmup_updates` and `apply_warmup` of `warmup_section.hpp`. This
file needs no device.

## read_text, RefusedRow

`read_text` parses a text and reads it as the `warmup` value. A `RefusedRow` holds a value the
reader refuses and what its message names.

## ANullSectionStatesNoWarmup, TheMembersAreReadIntoTheOptions

A null value reads as no warmup; an object of `epochs`, `min_updates` and `momentum` reads into
the three members of `WarmupOptions`.

## TheValueIsRefused

Suite `Small_WarmupSectionRefusal`: an array, an unknown key, a momentum of 1, a negative length
and a ramp of no epoch and no update return `InvalidDescription` naming what is wrong.

## AWarmupLastsItsEpochsAndAtLeastItsLeastUpdates

At 10 updates an epoch, 3 epochs are 30 updates, 100 `min_updates` win over them, and a quarter
epoch rounds 2.5 updates to 3.

## EveryGroupRampsFromTheFirstUpdate

A warmup of 2 epochs at 10 updates gives every group 20 updates from update 0 with its momentum,
and leaves a group's `warmup_initial_lr` as stated.

## AStartRateWithoutAWarmupIsRefused

A group with a `warmup_initial_lr` in a run with no `warmup` returns `InvalidDescription` naming
the group and the key.
