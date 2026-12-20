# tests/core/graph/test_fusion_section.cpp


Suites: `Small_FusionSection`, `Small_FusionSectionRefusal`.

Tests `read_fusion_section` and `FusionSection::options` of `fusion_section.hpp`. This file needs
no device.

## section_from, RefusedRow

`section_from` parses JSON text as the `fusion` value of a training file. A `RefusedRow` holds a
value the reader refuses and a part of the message it must give.

## ANullValueFusesEveryForm

A null value, which is what a file without the key holds, reads as an enabled pass with an empty
disabled list.

## FalseTurnsThePassOff

The boolean `false` reads as a pass that is not enabled.

## AnObjectListsItsDisabledFormsInFileOrder

An object with `"disabled": ["exp-sub-scale", "gemm+bias+relu"]` reads as an enabled pass whose
disabled list is `FusedForm::ExpSubScale` then `FusedForm::GEMMBiasReLU`.

## AnObjectWithoutEnabledFuses

An object that states only an empty `disabled` list reads as an enabled pass.

## TheOptionsCarryTheSwitchAndTheDisabledForms

A section that is not enabled and disables `GEMMBias` and `GEMMBiasTanh` returns `FusionOptions`
with `enabled` false, those two forms in `disabled` and an empty `observed`.

## TheValueIsRefused

Suite `Small_FusionSectionRefusal`, eight rows. Each returns `InvalidDescription` naming `fusion`
and the part of its row.

| Row | Value | The message names |
| --- | --- | --- |
| `AString` | `"off"` | "must be a boolean or an object" |
| `AnUnknownKey` | `{"forms": []}` | "the key 'forms'" |
| `EnabledThatIsNoBoolean` | `{"enabled": 1}` | "fusion 'enabled'" |
| `DisabledThatIsNoArray` | `{"disabled": "gemm+bias"}` | "fusion 'disabled'" |
| `AnEntryThatIsNoString` | `{"disabled": [3]}` | "fusion 'disabled' entry 0" |
| `AnEntryThatIsNoForm` | `gemm+bias` then `conv+bn` | "entry 1 is 'conv+bn', which is no fused form" |
| `TheNameOfNoForm` | `{"disabled": ["none"]}` | "'none', which is no fused form" |
| `AFormNamedTwice` | `gemm+bias` twice | "entry 1 names 'gemm+bias' a second time" |
