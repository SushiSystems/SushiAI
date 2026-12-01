# Failure contract

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-12 | P2 | open | Observe that a dropped recording releases storage and scratch | a test counts the engine's storage and scratch before and after a failed `record_and_run()` and sees both back where they started |  |  |  | 2026-10-24 |
| B-13 | P2 | unmeasured | Show that the fused and plain GEMM epilogues agree under `ForceReference` | a test runs a fused and a plain GEMM epilogue under `ForceReference`, and the comment of `DeviceFusionSelector` cites its result |  |  |  | 2026-10-25 |
