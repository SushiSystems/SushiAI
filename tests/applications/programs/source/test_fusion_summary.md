# tests/applications/programs/source/test_fusion_summary.cpp


Suite: `Small_FusionSummary`.

Tests `count_fused` and `count_declines` of `fusion_summary.hpp` over records built by hand, so
no graph is fused.

## FusedChainsAreCountedByFormInTheOrderOfFirstAppearance

Three chains, `gemm+bias+relu`, `gemm+bias`, `gemm+bias+relu`, give two counts: 2 for
`gemm+bias+relu`, then 1 for `gemm+bias`.

## RefusedChainsAreCountedBySubjectAndReason

Three chains that would have become `gemm+bias+relu`: two refused because a value is observed
and one because a value has other consumers. The counts are 2 for the first reason and 1 for
the second, in that order.

## AChainWithNoFormIsNamedByItsOperation

A refused chain whose form is `none` and whose operation is the gelu is counted under
`sushiai.gelu`, the declared name of the operation.

## AReportOfNothingGivesNoCount

Empty spans give empty counts.
