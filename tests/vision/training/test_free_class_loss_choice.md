# tests/vision/training/test_free_class_loss_choice.cpp

Suites: `Small_FreeClassLossChoice`.

Tests `read_free_class_loss` of `free_class_loss_choice.hpp`. The section is built in memory; no case
needs a device or a file.

### OnlyVarifocalAndMatchabilityReadTheQuality

A section with no `class_loss` and one naming `bce` give a loss that reads no IoU; `varifocal` and
`mal` give one that does.

### AnUnknownTypeIsRefusedNamingTheAcceptedOnes

`dice` fails with `InvalidDescription` naming the accepted types, and a member with no `type` fails
naming `type`.

### AKeyOfAnotherTypeIsRefused

`mal` refuses `alpha` and `bce` refuses `gamma`.

### ANegativeGammaIsRefused

A gamma of -1 fails for both `mal` and `varifocal`.
