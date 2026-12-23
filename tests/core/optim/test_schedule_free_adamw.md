# tests/core/optim/test_schedule_free_adamw.cpp


Suites: `Small_ScheduleFreeAdamW`, `Small_ScheduleFreeAdamWOptions`.

Tests `Optim::ScheduleFreeAdamW` of `schedule_free_adamw.hpp` on the host backend, over a slot "weight" at (3, 4) that
decays and a slot "bias" at (0.5, -0.5) that does not. The reference is the paper's y and z
spelled in double in the test file, with c from the squared largest rate so far, over five steps
whose rate rises to 0.2 and falls. Values are compared within 256 unit roundoffs of float.

## AnOptionOutsideItsRangeIsRefused

Each row's option outside its range fails with `InvalidDescription` and the option's name.

## FiveStepsEqualTheReference

Five steps leave both slots where the reference's y ends.

## TheEvaluationWeightsAreTheAverageAndLeavingRestoresTheTrained

After three steps the evaluation weights are the reference's x, and leaving them puts back y on
the same bits.

## AnEvaluationIsEnteredOnceAndLeftOnce

Leaving before entering and entering twice fail with `InvalidDescription`.

## AResumedRunIsBitIdentical

A run that stops after two steps, moves its parameters and run state into a new optimizer and
takes three more ends on the same bits as five steps in one run.

## TheUpdateReplays

`is_replay_invariant()` is true.

## ACompositeEvaluatesAndSavesPartByPart

A composite of this optimizer and a `Lion` offers evaluation weights and lists this part's host
scalars behind `part0.`.
