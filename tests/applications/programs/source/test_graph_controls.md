# tests/applications/programs/source/test_graph_controls.cpp


Suites: `Small_GraphControls`, `Small_GraphControlsLine`, in `sushiai_programs_tests`.

Tests `GraphControls` of `graph_controls.hpp` over the tiny run's training file at version 7. This
file needs no device.

## read_controls, LineRow

`read_controls` reads the controls of the tiny run's file with the given members after its epochs.
A `LineRow` holds such members and the line the header of the run prints for them.

## AFileWithoutTheKeysKeepsTheDefaultOptions

A file with none of `precision`, `fusion` and `rematerialise` leaves `Train::GraphOptions` with no
precision policy, fusion enabled with nothing disabled, rematerialisation on and no loss scaling.

## AnFp16FileNarrowsAndScalesTheLoss

`"precision": "fp16"` gives the options a policy named "mixed", the one `precision()` returns, and
sets `loss_scaling`.

## AnFp16FileThatTurnsScalingOffScalesNoLoss

An fp16 object with `"loss_scaling": false` gives the options a policy and leaves `loss_scaling`
unset; `loss_scaling()` holds no options.

## TheLossScaleOptionsAreTheOnesTheFileStates

An fp16 object whose `loss_scaling` states `"initial": 1024` holds options with that initial
scale.

## TheFusionAndTheRematerialisationReachTheOptions

A file that disables `gemm+bias+gelu` and states `"rematerialise": "off"` gives the options an
enabled fusion pass with `FusedForm::GEMMBiasGELU` disabled and `rematerialise` false.

## AFileThatScalesTheLossOverAClusterIsRefused

A file with `"precision": "fp16"` and a `cluster` section returns `Unsupported` naming "scales the
loss", `'cluster'` and `"loss_scaling": false`.

## AClusterFileThatTurnsScalingOffIsRead

A file with a `cluster` section and an fp16 object that states `"loss_scaling": false` is read.

## ARefusedSectionRefusesTheControls

A file that states `"rematerialise": "checkpoint"` returns `InvalidDescription` naming
`rematerialise` and `'checkpoint'`, the refusal of the section reader.

## TheLineNamesThePrecisionAndTheFirstScale

Suite `Small_GraphControlsLine`, five rows.

| Row | The file states | The line |
| --- | --- | --- |
| `NoKey` | nothing | `fp32` |
| `Fp16` | `"precision": "fp16"` | `fp16, loss scale from 65536` |
| `Fp16WithoutScaling` | fp16 with `"loss_scaling": false` | `fp16` |
| `Fp16AtTheLargestScale` | fp16 with an initial scale of 1073741824 | `fp16, loss scale from 1073741824` |
| `Fp32WithScaling` | fp32 with `"loss_scaling": true` | `fp32, loss scale from 65536` |
