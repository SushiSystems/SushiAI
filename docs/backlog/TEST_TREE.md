# Test tree

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-178 | P1 | open | Bring the cases that broke a limit on the CI runners within it | The two DetectAnchorReview cases, Yolov5nBiasInit LeavesTheBoxEntriesAtZero and DropoutMask TheKeptFraction run within their limits on CI |  | `tests/budget_exemptions.toml` |  | 2026-11-14 |
| B-193 | P1 | open | Bring medium shard 7of17 of the vision tests back under its 240 s timeout | No medium case of sushiai_vision_tests takes over 5 s after the fixture, and shard 7of17 passes inside its timeout in a parallel gating run |  | `cmake/SushiAITestProgram.cmake` |  | 2026-11-24 |
