# tests/vision/blocks/test_rotary_embedding_2d.cpp

Suites: `Small_BlockRotaryEmbedding2D`. Runs on `Graph::HostEvaluator`.

Tests `RotaryEmbedding2D::columns_of` and its turn.

## ASquareGridIsReadFromTheTokenCount

Ten tokens with one register read as a 3 by 3 grid.

## AStatedWidthDividesThePatches

A stated width of 4 reads 12 patches and refuses 10.

## AnUnfillableGridAndAnOddGroupAreRefused

Three tokens fill no square, and a group width of 6 is no multiple of 4.

## TheRegisterTokensDoNotTurn

Over [1, 5, 4] with one register, row 0 keeps its value and row 4, patch (1, 1), turns its
first pair by y and its second by x, each at angle 1.
