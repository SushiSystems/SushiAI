# tests/applications/programs/source/test_training_inspection.cpp


Suites: `Small_InspectedSpec`, `Small_InspectedFile`, `Medium_TrainingInspection`,
`Small_TrainingInspectionPrint`.

Tests `inspected_spec`, `check_inspected_file`, `inspect_training_file` and
`print_training_inspection` of `training_inspection.hpp`. The medium cases build the tiny run of
`tiny_run_files.hpp` on a `HostExecutionBackend`: a model of 92 float32 scalars, 368 bytes,
`rings` in two batches of 8 rows, and `adamw`.

## ADryRunOpensNoSinkAndReadsNoWeights, ADryRunResumesNoCheckpoint

A file that states metric sinks and weights gives a file with neither. A file that resumes a
checkpoint gives a file that resumes none.

## WhatTheRunHoldsMemoryForIsKept

An average, a validation, a `grad_accum_steps` of 2, the model path and the optimizer type come
through unchanged.

## AFileWithAClusterSectionIsRefused, AFileWithTwoStartsIsRefused

`check_inspected_file` refuses a file with a cluster section as `Unsupported`, naming the file,
and a file that states both weights and a resume as `InvalidDescription`.

## TheDryRunOfTheTinyFileReportsItsModelItsDataAndItsBytes

The inspection lists 4 parameters of 92 scalars, the objective `cross_entropy`, the data
`rings (2 x 8)` and no average. The parameters take 368 bytes, their gradients 368 and the two
moments of `adamw` 736. The last output the model publishes has the extents `[8, 4]`: 8 rows
and 4 classes.

## AFileWithAnAverageReportsItAndItsBytes

With `"ema": {"decay": 0.5, "warmup_tau": 0}` the description of the average names
`exponential`, and the kept run state is one copy of the weights, 368 bytes.

## ADryRunReadsNoWeightsAndWritesNoSink

The file names weights that do not exist and a JSONL sink in a scratch folder. The inspection
succeeds, and the sink file does not exist behind it.

## printed_inspection

An inspection built by hand: one float32 parameter `[2, 3]`, 24 bytes of parameters and of
gradients, 48 of optimizer state, one activation arena of 2048 bytes holding 3 buffers that
take 4096 bytes one by one, so `24 + 24 + 48 + 2048 = 2144` bytes in all; the output `logits`
`[8, 4]`; 12 nodes before fusion and 10 behind it; two `gemm+bias` chains fused and one
`gemm+bias+relu` refused because a value is observed.

## TheReportHoldsTheHeaderTheFusionAndTheMemory

The text holds the seven header lines, the totals of the model, the output line, the graph, the
fused and the declined line, whose reason is the sentence `Graph::fusion_decline_reason`
returns, and the seven memory lines. The total is `2.09 KiB (2144 bytes)`. Without a budget the
word `budget` does not appear.

## ARunUnderItsBudgetPrintsTheBytesLeft

With a budget of 4096 bytes the report says the run holds `4096 - 2144 = 1952` bytes less and
lists no remedy.

## ARunOverItsBudgetPrintsTheExcessAndItsRemedies

With a budget of 1024 bytes the report says the run holds `2144 - 1024 = 1120` bytes more and
lists the remedy of a smaller batch and that of a one-buffer optimizer.

## AGraphWhoseFusionIsOffSaysSo, ArenasThatOverlapNoBufferPrintWhy

An inspection whose fusion did not run prints `12 nodes; fusion is off` and no fused line. An
inspection with a reuse note prints it under the memory lines.
