# Report: the build and the test run of TRAINING_ENGINE phases 1 to 6

**Status:** Open — written 2026-12-20; B-234 holds the code written after the runs below
**Implements:** TRAINING_ENGINE phase 1, TRAINING_ENGINE phase 2, TRAINING_ENGINE phase 3, TRAINING_ENGINE phase 4, TRAINING_ENGINE phase 5, TRAINING_ENGINE phase 6

Branch `main` at `232f5ae1` with the working tree of 2026-12-20 on top, nothing committed. Debug
tree `build/default-debug`, on the owner's machine (Ryzen 7600X, RTX 3080 Ti).

## Runs

| Run | Command | Result |
| --- | --- | --- |
| Build 3 | `sa build` | Exit 0. Phases 1 to 5 |
| Test run 1 | `sa test` | Exit 8. 75 of 80 test sets passed; 5 cases failed |
| Build 4 | `sa build` | Exit 0. Phase 6 and the fixes of the 5 cases |
| Test run 2 | `sa test` | Exit 0. 82 of 82 test sets passed in 38.72 s; the budget gate passed at 92 s summed, 39 s wall of 600 s |
| Filter run | `sa test --filter` over the lifecycle suites | Every case of `Medium_RunLifecycle`, `Medium_ValidationPass`, `Medium_RunCheckpointStore`, `Small_RunLifecycle`, `Medium_ValidationRunner`, `Small_RunMonitor` and `Small_MetricSink` passed |

The 5 cases of test run 1 failed for reasons in the tests, not in the units: two
`Medium_CheckpointAverage` cases shared one scratch folder across shards, `Small_Ops` counted 92
declared names where the table now holds 99, a registry case used `lion` as its unknown type, and
a refusal case expected another quote style. Each was fixed at its source and passed in test
run 2.

## What the runs cover, phase by phase

| Phase | State | Cases that carry its criterion |
| --- | --- | --- |
| 1 | verified | `Medium_LossScalingWholeStep.AnOverflowInOneGradientFreezesEveryParameter`; `Medium_TrainingProgram.AnFp16FileOfVersionSevenCompilesOnce` |
| 2 | verified | The curve cases of `Small_WSDSchedule`, `Small_OneCycleSchedule`, `Small_CosineRestartsSchedule`, `Small_LinearSchedule` and `Small_InverseSqrtSchedule`, each within a few roundoffs of double; `Small_RateScheduleRegistryTypes`, one row a type |
| 3 | verified | `Medium_MicroBatchStep.FourBatchesOfEightMatchOneBatchOfThirtyTwo`, over an SGD with two groups; the assigner suites for the role, pattern, layer-decay and muP rules |
| 4 | verified | `Medium_TrainerAfterUpdate.TheAverageIsTheRecurrenceOverTheWeightsOfEachStep`; `Medium_WeightEMA.AStepTheScalerSkipsLeavesTheShadowAndTheCount`; `Medium_TrainingProgram.AResumedRunWritesTheAveragedWeightsOfTheUninterruptedOne`, byte for byte; `Medium_CheckpointAverage` for the uniform mean of files |
| 5 | built | `Small_Lion`, `Small_MuSGD` and `Small_MuonDirection` against host references. The second half of the criterion, the state through a run checkpoint, has no recorded run: the `Lion` and `MuSGD` rows of `Medium_RunCheckpointResume` were written after build 4 |
| 6 | verified | `Medium_RunLifecycle`: two records an epoch with a validation, a run of five epochs ended behind epoch 2 by a patience of 1, `best.sushi` and `last.sushi` written, one `epoch_` file left by `keep_top_k` 1, a resumed run appending its records |

## Not covered by a run

- Phase 5: the run-checkpoint round trip of the Lion and MuSGD state (above). MuSGD has no
  cross-check against the Ultralytics optimizer, and its refusal of half and BF16 parameters has
  no case.
- Phase 6: `use_ema` validation from a training file end to end (the pass and the weight swap are
  each tested apart); the refusal of the five keys inside the anchor, anchor-free and cluster
  runs (`check_no_lifecycle` itself is tested); a CSV sink through `sushiai train`; the lifecycle
  beside `grad_accum_steps` above 1. The cluster run's source is compiled only by
  `sa build --distributed`, which did not run.
- Phase 4: an average in a float64 model, and `ema` in the anchor and anchor-free runs.
- Phase 3: a buffer update in each batch of a `MicroBatchStep`.

## Written after build 4

No build and no C++ test ran over the code below. Each file passed `clang -fsyntax-only` against
the default Debug tree, and `python -m sushicore.tools check .` is clean over the tree. B-234
builds and tests it.

| Phase | State | What was written |
| --- | --- | --- |
| 14 | building | The save on SIGINT and SIGTERM and `SignalStopRequest` |
| 9 | building | The `"adopt"` and `"cautious_adamw"` rows |
| 7 | building | `GradientTransformChain` and its transforms |
| 8 | building | `CompositeOptimizer`, `Muon`, the orthogonalizer registry and `route_slots` |
| 13 | building | `LRFinder` and its units in `layers/train`, `sushiai lr-find`, `sushiai inspect`, and `make_run_trainer` and `run_header_text`, which moved code out of `trainer_run.cpp` and `training_program.cpp` |

The same work changed built code: `trainer_run.cpp` (phase 13) and `training_program.cpp`
(phases 13 and 14) are among the sources B-234 rebuilds. The Python command line was tested:
`python -m pytest tests -p no:cacheprovider` in `cli/` passed 201 of 201 with `sa lr-find` and
`sa inspect` in it.

## Backlog

- Opened B-225 to B-233 during the work; B-231 (validation loss), B-232 (lifecycle keys in the
  detection runs) and B-233 (lifecycle keys in a cluster run) are the limits of phase 6.
- Opened B-234 for the build and the test run of everything written after build 4, and
  B-239 to B-242 for the limits of phase 13.
- Closed B-108 and B-39.
