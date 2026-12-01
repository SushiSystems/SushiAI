# Agent instructions

Standard: sushiskills
Company layer: sushisystems

This repository holds SushiAI, the model library of the Sushi libraries: SushiRuntime runs its task
graph and SushiBLAS does all of its compute. It follows the Sushi Systems skills: load
`sushiskills` and `sushisystems-specific` before working here; they name the skill each task needs.

Build, test and run through `sa` only (`sa build`, `sa test`, `sa run <target>`, `sa docs`);
never call CMake, Ninja or CTest directly.

SushiAI compiles as C++17, like SushiRuntime and SushiBLAS: `SushiRuntime::span` chooses between
`std::span` and its own shim on `__cplusplus`, so a SushiAI built as C++20 over C++17 libraries
splits one build across two ABIs.

`sa build` builds or reuses a package of each Sushi library at the tag `cli/sushistack.deps.toml`
pins and passes CMake its `<Package>_DIR`; no checkout beside this one is needed.

Check before reporting work as finished:

```
python -m sushicore.tools check .
```

<!-- agent-block:begin -->
## Backlog and design

1. Session start, when the owner gave no task: `sa backlog next`. Take what it gives. A task
   from the owner comes first.
2. A defect or limitation turns up: `sa backlog add issue ...` or `sa backlog add work ...`
   at once.
3. Before changing a module: `sa design owner <path>`, and `sa backlog here <path>` for
   the open entries on it.
4. Finishing: `sa backlog close <ID>` in the same commit, and the changelog line it prints.
   The commit message ends with `Backlog: <ID>`, or `Backlog: none (<reason>)`; an open entry on a
   changed file is closed or named there.
5. Once per clone: `python -m sushicore.tools install-hooks .`.

State is read with these commands. It is never read from a markdown file or the git log.

## Skills

Load `sushiskills` and `sushisystems-specific` before any work. With each doctrine skill a task
loads, load the Sushi skill that `sushisystems-specific` names beside it.
<!-- agent-block:end -->
