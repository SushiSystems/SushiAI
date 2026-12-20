# tests/core/graph/test_rematerialise_section.cpp


Suites: `Small_RematerialiseSection`, `Small_RematerialiseSectionRefusal`.

Tests `read_rematerialise_section` of `rematerialise_section.hpp`. This file needs no device.

## section_from, RefusedRow

`section_from` parses JSON text as the `rematerialise` value of a training file. A `RefusedRow`
holds a value the reader refuses and a part of the message it must give.

## ANullValueRecomputesIm2col

A null value, which is what a file without the key holds, reads as true.

## Im2colRecomputes

The string `"im2col"` reads as true.

## OffRecomputesNothing

The string `"off"` reads as false.

## TheValueIsRefused

Suite `Small_RematerialiseSectionRefusal`, three rows. The boolean `false` and the object
`{"mode": "off"}` return `InvalidDescription` naming `rematerialise`. The string `"checkpoint"`
returns `InvalidDescription` naming `'checkpoint'` and the two values the key takes.
