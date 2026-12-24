# tests/applications/programs/source/test_omitted_entries.cpp

Suite: `Medium_OmittedEntries`, in `sushiai_programs_tests`.

Tests `draw_omitted_entries` of `applications/programs/source/omitted_entries.hpp`. The model is one
linear row of 4 inputs and 3 outputs, and every element of its state holds 3 before the call.

## AnAdapterEntryTakesTheStartItDeclares

With a fake quantisation attached, the three weight scales and the input scale hold 0 afterwards.

## AStateWithoutAnAdapterIsNotDrawn

The weight and the bias of the plain row still hold 3.

## AnEntryAFreshPatternNamesIsDrawn

With the pattern `0.bias` the bias holds the 0 it declares.
