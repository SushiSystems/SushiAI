# tests/layers/nn/test_rotary_turn.cpp

Suites: `Medium_RotaryTurn`, `Small_RotaryTurn`.

Tests `NN::RotaryTurn`; `Language::Blocks::RotaryEmbedding` turns through the same function.

## TurnsASequenceByItsPosition

Pair p of row t is the rotation of the input pair by t * base^(-p / pairs).

## TurnsAMapByItsRowAndItsColumn

The first pairs turn by y and the other pairs by x.

## AModelFileRowChecksItsWidth

A width of 6 fits a sequence and not a map.

## GridTablesLeaveTheLeadingRowsUnturned

One unturned row before a 2 by 3 grid with two pairs has angle 0; the last position turns its
first pair by y = 1 and its second by x = 2.
