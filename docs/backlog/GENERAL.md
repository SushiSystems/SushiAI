# General

| ID | Pri | State | Title | Done when | Blocked by | Source | Origin | Opened |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-238 | P1 | open | A float64 parameter is stepped with scalars rounded to float32 | A float64 slot stepped at the rate 0.1 equals its double reference within roundoffs of double |  | `modules/core/optim/include/SushiAI/optim/step_scalars.hpp` |  | 2026-12-20 |
| B-243 | P0 | blocked | CI is red: the CLI imports sushicore.tree_variants, which no sushicore release has | constraints.txt and pyproject.toml pin a sushicore tag that has tree_variants, and a CI run passes its build step | external: sushicore needs a tag after v0.25.8, which is the owner's release | `cli/sushiai/services/build_trees.py` |  | 2026-12-22 |
| B-244 | P1 | open | Complete the planned phases of every design topic | Every phase the plan lists is built with its tests, and one build and one test run of them pass |  | `docs/agent/2026_12_22_PLANNED_PHASES/PLAN.md` |  | 2026-12-22 |
| B-249 | P1 | open | initialization residual keys do nothing to a network built from add rows | A model file's add row marks what ends its branch, or residual_depth on such a model is refused |  | `docs/design/ADAPTATION/MODERN_LAYERS_AND_INIT.md` |  | 2026-12-22 |
| B-250 | P1 | open | The seed of a training file does not change the initial weights | Two files that differ only in seed start from different weights, or the training file states the initialiser seed |  | `docs/design/ADAPTATION/MODERN_LAYERS_AND_INIT.md` |  | 2026-12-22 |
