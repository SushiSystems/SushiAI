# tests/applications/programs/source/test_command_line.cpp

Suite: `Small_CommandLine`, in `sushiai_programs_tests`.

## ReadsFlagsAndPositionalWordsInOrder

A positional word, a short form whose value starts with `-`, a switch typed twice and a lone `-`
come back in order, the short form under its flag's name.

## RefusesAnUnknownFlag

`--bits` is refused with the program and its usage line.

## RefusesAFlagWithoutItsValue

`--name` at the end of the line is refused with "names no stem".

## RefusesAValuedFlagGivenTwice

`-o` followed by `--output` is refused as `--output` given twice.
