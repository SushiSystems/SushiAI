# test_multi_scale_family.cpp

Suite `Medium_MultiScaleFamily`, over families that count what they are given. The schedule has
the sizes 2 by 2 and 4 by 4 drawn every batch, and seed 7 draws 1, 0, 0, 1, 0.

## ABatchOfAnotherSizeReachesItsFamilyResized

The first batch reaches the 4 by 4 family: its images are resized to [1, 4, 4, 1], its box
doubled, and no update follows.

## ARestoredCountIsSplitAsTheScheduleDrewIt

`restore_run_count(5)` gives the 2 by 2 family 3 batches and the 4 by 4 family 2.

## ABatchIsFollowedByItsUpdateWhenAsked

With `updates_each_batch`, one batch applies one update.
