# Eager front end

**Status:** Open — phases 2 to be verified
**About:** How a SushiAI program traces its model again on every step and compiles and records again only the regions whose structure changed.
**Modules:** modules/core/eager

## Problem

A model whose structure can change from one step to the next cannot be compiled once and
replayed. `modules/core/eager` traces the model on every step, signs each region of
the trace, and compiles and records again only the regions whose signature changed.

## Solution

The specification the module was built from is
the eager front end spec in the version history.

Ruled on 2026-12-20 by the engineer, when the owner asked for each topic to own the modules its
subject lives in: this topic owns `modules/core/eager`. [PROFILING](../PROFILING/README.md) owns
the profile modules alone, and the zones of an eager session keep its rule that
`<SushiAI/profile/profile.hpp>` enters no public header.

## Literature review

None.

## Design

The module's units, its two lanes and its refusals are in `modules/core/eager/README.md`.

The phases of an eager session, one dynamic graph per stretch between two reads, are not built.
Their plan is the eager phases plan in the version history; the open work on them is
`sa backlog list --area EAGER_FRONT_END`.

## Phases

| Id | Phase | State |
| --- | --- | --- |
| 1 | The eager front end: a model traced on every step, each region signed, and only a region whose signature changed compiled and recorded again (PROGRAMME stage 5, eager front end work folder in the version history). Done when: a model traced under scopes trains to the loss of the compiled path and a changed scope rebuilds its own regions alone | verified |
| 2 | The phases of an eager session: one dynamic graph per stretch between two reads, so a step can be read in the middle (eager phases work folder in the version history). Done when: a value read between two stretches equals the compiled path's and the stretch after it is traced once | planned |

## Open questions

- **The phases of an eager session.** The decisions the eager phases plan in the version history
  puts to the owner are not ruled, so phase 2 has no interface yet.
