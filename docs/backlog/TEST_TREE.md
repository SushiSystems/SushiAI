# Test tree

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-168 | P2 | open | Give every test a name and suite that check_test_odr accepts | check_test_odr.py prints nothing for this repository and its known findings are gone |  |  |  | 2026-11-11 |
| B-169 | P2 | open | Bring the one-step cluster run test back under the medium limit | Medium_ClusterRun.RegressionOneStepFromAFileMatchesTheSingleMachineStep runs under 5 s alone and leaves tests/budget_exemptions.toml |  | `tests/applications/programs/source/test_cluster_run.cpp` |  | 2026-11-11 |
| B-178 | P1 | open | Bring the cases that broke a limit on the CI runners within it | The two DetectAnchorReview cases, Yolov5nBiasInit LeavesTheBoxEntriesAtZero and DropoutMask TheKeptFraction run within their limits on CI |  | `tests/budget_exemptions.toml` |  | 2026-11-14 |
| B-193 | P1 | open | Bring medium shard 7of17 of the vision tests back under its 240 s timeout | No medium case of sushiai_vision_tests takes over 5 s after the fixture, and shard 7of17 passes inside its timeout in a parallel gating run |  | `cmake/SushiAITestProgram.cmake` |  | 2026-11-24 |
