# api_docs.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Builds the API reference with Doxygen."""

from __future__ import annotations

from pathlib import Path

from ..config import find_project_root
from .toolbox import Toolbox

#: The generated documentation and the Doxyfile it is built from, below the checkout.
K_DOCS_DIR = Path("build") / "docs"
K_DOXYFILE = Path(".config") / "doxygen" / "Doxyfile"


def docs(tools: Toolbox) -> int:
    """Builds the API reference into build/docs/api-site and returns Doxygen's exit code."""
    tools.console.header("Doxygen Generation")
    root = find_project_root()
    cfg = tools.load_config()
    env = tools.load_build_env(cfg, root / K_DOCS_DIR.parent)
    (root / K_DOCS_DIR).mkdir(parents=True, exist_ok=True)
    return tools.driver.doxygen(cfg, root / K_DOXYFILE, root, env)
