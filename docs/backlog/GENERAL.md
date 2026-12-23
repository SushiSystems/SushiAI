# General

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-238 | P1 | open | A float64 parameter is stepped with scalars rounded to float32 | A float64 slot stepped at the rate 0.1 equals its double reference within roundoffs of double |  | `modules/core/optim/include/SushiAI/optim/step_scalars.hpp` |  | 2026-12-20 |
| B-243 | P0 | blocked | CI is red: the CLI imports sushicore.tree_variants, which no sushicore release has | constraints.txt and pyproject.toml pin a sushicore tag that has tree_variants, and a CI run passes its build step | external: sushicore needs a tag after v0.25.8, which is the owner's release | `cli/sushiai/services/build_trees.py` |  | 2026-12-22 |
| B-244 | P1 | open | Complete the planned phases of every design topic | Every phase the plan lists is built with its tests, and one build and one test run of them pass |  | `docs/design/README.md` |  | 2026-12-22 |
| B-261 | P2 | open | SAM, adapters, teachers, ViT tokens, TTA views and host checkpoints fail until fixed | Each defect in the detail file has a passing test in a green sa test run and its fix is committed. |  | `modules` |  | 2026-12-24 |
