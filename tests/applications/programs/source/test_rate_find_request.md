# tests/applications/programs/source/test_rate_find_request.cpp


Suites: `Small_RateFindRequest`, `Small_RateFindRequestRefusal`.

Tests `read_rate_find_request` of `rate_find_request.hpp`, which reads the words behind
`sushiai lr-find` into a training file and a `Train::RateSweepOptions`. The reader checks the
shape of the line only; whether the sweep is one `check_rate_sweep` accepts is decided when the
finder is made.

## ABareFileKeepsTheDefaultSweep

`train.json` alone gives that file and the defaults: `1e-7` to 10, 100 steps, a smoothing of
0.98 and a stop factor of 4.

## EveryFlagSetsItsOption

The five flags with the values `1e-5`, `0.5`, `50`, `0.75` and `8` set the first rate, the last
rate, the steps, the smoothing and the stop factor to those values.

## AFlagMayStandBeforeTheFile

`--steps 7 runs/train.json` gives 7 steps and the file `runs/train.json`.

## AWholeAndANegativeNumberAreReadAsValues

`--max-rate 2` is the rate 2.0, and `--min-rate -1` is the value -1 although it opens with a
dash: the word behind a flag is always its value.

## ALineTheProgramCannotReadIsRefused

Seven rows, each `InvalidDescription`: no file, a second file, an unknown flag, a flag without a
value, a flag given twice, `--steps 1.5`, and `--min-rate "low"`. The first five quote the usage
line; the last two name the flag and the kind of number it takes.
