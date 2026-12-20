# tests/layers/train/test_trainer/test_after_update.cpp


Suites: `Medium_TrainerAfterUpdate`.

Tests `TrainerOptions::after_update` of `trainer.hpp` with an `Optim::WeightEMA` as the recorder,
over a classifier of two linear layers trained by SGD on the engine of the program. The average
has a decay of one half and no warm-up, so its share of every update is one half.

## data_options, shadow_of, average_towards

`data_options` describes four batches of eight rows. `shadow_of` returns the shadow an average
keeps of a named tensor. `average_towards` moves each element of a host copy half of the way
towards a live value, in double precision; it is the oracle of the recurrence.

## prepare_parts, prepare, run_batch, run_and_average

`prepare_parts` builds the classifier, its state, the SGD optimizer, the data and an average over
every tensor `Train::bind_ema_slots` lists. `prepare` adds a trainer whose update reads a count of
batches and that records the average behind its update. `run_batch` runs the step of one batch.
`run_and_average` runs a batch and then moves the expected values towards the first weight.

## TheRecorderFollowsEveryStep

Three steps of a trainer that updates in every step leave `followed()` at 3.

## TheAverageIsTheRecurrenceOverTheWeightsOfEachStep

The expected shadow of the first weight starts as the weight and moves half of the way towards its
value after each of three steps. The shadow matches it within 64 unit roundoffs of float32.

## ABatchOfAnAccumulatingTrainerIsNoUpdate, AnAppliedUpdateIsOneUpdateOfTheRecorder

With two batches per update, two steps leave `followed()` at 0 and `apply_update` raises it to 1.

## ARecorderBesideAPerStepOptimizerIsRefused

`Trainer::make` with `OptimizerPlacement::PerStep` and a recorder returns `InvalidDescription` that
names `after_update` and the placement.
