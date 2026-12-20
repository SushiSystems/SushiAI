# tests/layers/train/test_metric_goal.cpp


Suite: `Small_MetricGoal`.

Tests `Train::parse_metric_goal` and `Train::improves` of `metric_goal.hpp`. Every expected
answer follows from the rule stated in the header: under `Minimise` a candidate improves when it
is below the best value minus the margin, under `Maximise` when it is above the best value plus
the margin.

## MinIsReadAsMinimise, MaxIsReadAsMaximise

The two spellings a training file may use give the two enumerators.

## AnotherSpellingIsRefusedWithBothSpellings

`"lower"` is `InvalidDescription`; the message names the text and both spellings.

## ASmallerValueImprovesUnderMinimise, ALargerValueImprovesUnderMaximise

0.4 against 0.5 improves under `Minimise` and 0.6 does not; the reverse holds under `Maximise`.

## AnEqualValueIsNoImprovement

0.5 against 0.5 with no margin improves under neither goal, so a flat metric counts as stale.

## AValueInsideTheMarginIsNoImprovement

With a margin of 0.1 and a best of 0.5, 0.45 is not below 0.4 and 0.35 is; 0.55 is not above 0.6
and 0.65 is.

## ACandidateThatIsNotFiniteNeverImproves

A NaN under `Minimise` and an infinity under `Maximise` are both refused as improvements.

## AFiniteCandidateImprovesOnABestThatIsNotFinite

A best of NaN stands for "none yet", so the first finite value replaces it under either goal.
