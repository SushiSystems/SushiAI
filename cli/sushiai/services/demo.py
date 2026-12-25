# demo.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the showcase demos and runs one."""

from __future__ import annotations

from collections.abc import Sequence

from .run import run_app
from .toolbox import Toolbox

#: The executable of each demo; see applications/examples/README.md.
K_DEMO_TARGETS = {
    "mlp": "sushiai_demo_mlp",
}


def demo_target(name: str) -> str | None:
    """Returns the executable that is the demo *name*, or None for an unknown demo."""
    return K_DEMO_TARGETS.get(name)


def demo(tools: Toolbox, name: str, app_args: Sequence[str] | None = None) -> int:
    """Runs the showcase demo *name*; an unknown name returns 2."""
    title = f"SushiAI Demo: {name}"
    target = demo_target(name)
    if target is None:
        tools.console.header(title)
        available = ", ".join(sorted(K_DEMO_TARGETS))
        tools.console.error(f"Unknown demo '{name}'. Available: {available}.")
        return 2
    return run_app(tools, target, title, list(app_args or ()))
