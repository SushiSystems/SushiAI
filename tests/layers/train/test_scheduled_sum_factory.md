# tests/layers/train/test_scheduled_sum_factory.cpp

Suites: `Medium_ScheduledSum`, `Small_ScheduledSum`.

Tests `scheduled_sum` over a cross entropy term that fades out and a focal term that fades in.

## HandsOverFromOneTermToTheOtherWithoutARecompile

The same compiled step gives the starting loss at epoch 0, the ending loss at epoch 2 and their mean at epoch 1 after the leaves are fed again.

## NamesItself

The objective reports `scheduled_sum`.

## RefusesARampItCannotRun

A missing `ramp_epochs` and an end where every weight is 0 are refused.
