# test_update_plan.cpp

Suite `Medium_UpdatePlan`, over one linear layer of four features and two classes.
`test_micro_batch_step.cpp` covers two steps summing into one plan.

## AnUpdateWithNoSummedBatchIsRefused

`run()` on a new plan returns `InvalidDescription` with "No batch has run since the last update",
and `pending()` stays 0.

## AnOptimizerThatIsNotReplayInvariantIsRefused

`make` over an AdamW of `UpdateKernel::Separate` returns `InvalidDescription` naming "Fused".
