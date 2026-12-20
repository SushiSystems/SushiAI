# tests/core/optim/test_agreement_mask.cpp


Suite: `Small_AgreementMask`.

Tests `Optim::AgreementMask` on the host backend. A case states a momentum, a gradient, a `beta`
of 0.5 unless it says otherwise, the inverse of the loss scale and a clip factor. The fixture
writes the three scalars into a `StepScalars`, records the mask of slot 0 through `record`, runs
it and reads the mask back. The expected values are worked by hand: an element is marked when
`(beta m + (1 - beta) g) g` is positive, and every marked element holds 1 over the share of marked
elements. One division is compared within 2 unit roundoffs of float32.

## AMaskIsKeptForEverySlot

`make` over two slots returns a mask whose `slot_count()` is 2.

## AnElementWhoseBlendAgreesWithItsGradientIsMarked

Momentum 1, -1, 1, -4 and gradient 1, 1, -1, 1 blend to 1, 0, 0 and -1.5. Only the first product
is positive, so the mask holds 4, 0, 0, 0: one element of four, divided by the mean 0.25.

## AMaskEveryElementAgreesInHoldsOnes

Four elements that all agree hold 1: the mean is 1.

## AMaskNoElementAgreesInHoldsZeros

Two elements that both disagree hold exactly 0. The mean is 0, and the floor keeps the division
finite.

## AGradientOfZeroAgreesWithNothing

A gradient of 0 makes the product 0, which is not positive: the mask is 0 and 2.

## AMeanUnderTheFloorDividesByTheFloor

One element of 2000 agrees, a mean of 0.0005. The element holds 1000, the quotient by
`K_AGREEMENT_FLOOR`, and not 2000.

## TheLossScaleIsTakenOutBeforeTheBlend

Momentum -1 and 1, gradients of 4 under an inverse loss scale of 0.25. The true gradients are 1,
the blends 0 and 1, and the mask 0 and 2. Blended at their scaled size the first element would
agree.

## TheClipFactorIsAppliedBeforeTheBlend

The same momentum and gradients under a clip factor of 0.25 and no loss scale give 0 and 2.
