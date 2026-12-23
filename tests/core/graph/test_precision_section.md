# tests/core/graph/test_precision_section.cpp


Suites: `Small_PrecisionSection`, `Small_PrecisionSectionRefusal`.

Tests `read_precision_section`, `precision_name` and `make_precision_policy` of
`precision_section.hpp`. This file needs no device.

## section_from, RefusedRow

`section_from` parses JSON text as the `precision` value of a training file. A `RefusedRow` holds
a value the reader refuses and a part of the message it must give.

## ANullValueNarrowsNothing

A null value, which is what a file without the key holds, reads as a section with no low type and
a null `loss_scaling`.

## TheStringFp32NarrowsNothing

The string `"fp32"` reads as a section with no low type.

## TheStringFp16NarrowsToHalf

The string `"fp16"` reads as a section whose low type is `DType::Half` and whose `loss_scaling` is
null.

## AnObjectStatesThePrecisionUnderType

The object `{"type": "fp16"}` reads as the string does.

## TheLossScalingOfAnObjectIsCarriedUnread

An object whose `loss_scaling` holds a key no reader knows is read, and the section holds that
object with its key: this reader checks nothing inside it.

## TheValueIsRefused

Suite `Small_PrecisionSectionRefusal`, eight rows. Each returns `InvalidDescription` naming
`precision` and the part of its row.

| Row | Value | The message names |
| --- | --- | --- |
| `ANumber` | `16` | "must be a string or an object" |
| `ABoolean` | `true` | "must be a string or an object" |
| `Bf16` | `"bf16"` | "'bf16', which is no precision" |
| `Fp8` | `"fp8"` | the two precisions of this build, `"fp32", "fp16"` |
| `AnObjectWithoutAType` | `{"loss_scaling": true}` | "has no 'type'" |
| `ATypeThatIsNoString` | `{"type": 16}` | "must be a string" |
| `AnUnknownTypeInAnObject` | `{"type": "bf16"}` | "precision 'type' is 'bf16'" |
| `StochasticRounding` | an fp16 object with `stochastic_rounding` | "does not accept 'stochastic_rounding'" |

## TheNameIsTheOneAFileSpells

`precision_name` returns "fp32" for a section with no low type and "fp16" for one that narrows to
half.

## ASectionThatNarrowsNothingBuildsNoPolicy

`make_precision_policy` returns a null pointer for a section with no low type.

## AHalfSectionBuildsTheMixedPolicy

`make_precision_policy` returns a policy named "mixed" for a section that narrows to half.

## AnIntegralLowTypeIsRefused

A section whose low type is `DType::Int32` returns `InvalidDescription` naming "int32", the
refusal of `MixedPrecisionPolicy::make`.
