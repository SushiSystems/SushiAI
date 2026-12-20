# tests/core/optim/test_loss_scale_section.cpp


Suites: `Small_LossScaleSection`, `Small_LossScaleSectionRefusal`.

Tests `read_loss_scaling` of `loss_scale_section.hpp`. This file needs no device. The defaults it
compares with are the ones `LossScaleOptions` documents: an initial scale of 65536, growth 2,
backoff 0.5, a growth interval of 2000, a floor of 1 and a ceiling of 1073741824.

## section_from, RefusedRow

`section_from` parses JSON text as the `loss_scaling` member of a training file's `precision`. A
`RefusedRow` holds a value the reader refuses and a part of the message it must give.

## ANullValueScalesTheLossOfARunThatNarrows

A null value read for a run that narrows returns the default options.

## ANullValueScalesNoLossOfARunThatNarrowsNothing

A null value read for a run that narrows nothing returns no options.

## FalseScalesNoLossOfARunThatNarrows

The boolean `false` read for a run that narrows returns no options.

## TrueScalesTheLossOfARunThatNarrowsNothing

The boolean `true` read for a run that narrows nothing returns the default options.

## AnObjectFillsEveryOption

An object that states the six keys returns options with an initial scale of 1024, growth 4,
backoff 0.25, a growth interval of 50, a floor of 2 and a ceiling of 4096.

## AnObjectKeepsTheDefaultsItDoesNotState

An object that states only `"initial": 256` returns that scale and the five other defaults.

## TheValueIsRefused

Suite `Small_LossScaleSectionRefusal`, eight rows. Each returns `InvalidDescription` naming
`precision 'loss_scaling'` and the part of its row.

| Row | Value | The message names |
| --- | --- | --- |
| `AString` | `"dynamic"` | "must be a boolean or an object" |
| `AnUnknownKey` | `{"scale": 8}` | "the key 'scale'" |
| `AnInitialThatIsNoNumber` | `{"initial": "high"}` | "'initial' must be a number" |
| `AFractionalInterval` | `{"growth_interval": 2.5}` | "'growth_interval' must be a whole number" |
| `AZeroInterval` | `{"growth_interval": 0}` | "'growth_interval' must be positive, but it is 0" |
| `ANegativeInterval` | `{"growth_interval": -3}` | "'growth_interval' must be positive, but it is -3" |
| `AnInitialThatIsNoPowerOfTwo` | `{"initial": 1000}` | "must be a power of two" |
| `AFloorAboveTheCeiling` | a floor of 64 over a ceiling of 8 | "above its ceiling" |
