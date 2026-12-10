# General

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-38 | P2 | decision | Choose whether the raw cache needs a tool of its own | the owner has ruled that the dataset build's `write_sample_cache` is the tool, or named a command that writes the cache without starting a run |  |  |  | 2026-10-25 |
| B-148 | P3 | decision | Decide whether sa test --label takes the shared labels instead of the suite names | the owner rules whether gating, all and package stay suite names or become --label small/medium/large with --all and a package flag |  |  |  | 2026-11-01 |
| B-167 | P2 | open | Close the readiness list and cut 0.1.0 | Every item of the release readiness list is closed and the 0.1.0 tag is cut |  | `docs/design/PROGRAMME/README.md` |  | 2026-11-11 |
| B-172 | P2 | decision | Release a SushiRuntime that carries in_process_transport for the distributed layer | A SushiRuntime tag holds SushiRuntime/in_process_transport/in_process_transport.hpp and sa build --distributed passes against the pin |  | `cli/sushistack.deps.toml` |  | 2026-11-14 |
| B-179 | P3 | open | Make the checker tests independent of where TMP points | sushicore.tools.check_all passes with TMP and TEMP set to a folder inside the repository |  |  |  | 2026-11-14 |
| B-209 | P2 | blocked | sa build links a sibling checkout over the pinned tag, so it can build an old library | the fix from the dependency is taken | external: the fix from the dependency | `cli/sushistack.deps.toml` | dependency | 2026-11-14 |
| B-212 | P2 | blocked | TSan: data race at SushiBLAS graph_task_sink.cpp:65, GraphPairTask body read on a worker | the fix from the dependency is taken | external: the fix from the dependency | `.github/workflows/ci.yml` | dependency | 2026-11-14 |
| B-221 | P2 | open | find_package(SushiAI) never looks for SushiProfiler, which the exported targets link | SushiAIConfig.cmake finds SushiProfiler when built with it, and tests/package configures against such a package |  | `cmake/SushiAIConfig.cmake.in` |  | 2026-12-11 |
| B-222 | P3 | open | sa test --filter help calls it a ctest regex; its example selects no case | The help says it is a GoogleTest filter on sharded tests, and the example filter selects the Small_Version cases |  | `cli/sushiai/cli.py` |  | 2026-12-11 |
