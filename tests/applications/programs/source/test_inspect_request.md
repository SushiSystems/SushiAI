# tests/applications/programs/source/test_inspect_request.cpp


Suites: `Small_InspectRequest`, `Small_InspectRequestRefusal`.

Tests `read_inspect_request` of `inspect_request.hpp`, which reads the words behind
`sushiai inspect` into a verb, a file and a budget.

## TheVerbModelTakesAModelFile, TheVerbTrainingTakesATrainingFile

`model model.json` gives the verb `Model`, that file and no budget. `training runs/train.json`
gives the verb `Training` and that file.

## ABudgetInMebibytesIsReadAsBytes

`--budget-mib 3` is `3 * 2^20 = 3145728` bytes, and `--budget-mib 8192` is
`2^33 = 8589934592`. The flag may stand behind the file or before it.

## ALineTheProgramCannotReadIsRefused

Twelve rows, each `InvalidDescription`: no word, the verb `graph`, a verb with no file, a second
file, an unknown flag, a budget for the verb `model`, a budget without a value, a budget given
twice, budgets of 0, of -4 and of 1.5, and a budget of `2^44` mebibytes, whose bytes a 64-bit
count cannot hold.
