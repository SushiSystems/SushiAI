# built_tree.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Finds a build tree that exists and the environment its programs run under."""

from __future__ import annotations

from pathlib import Path

from sushicore.sycl_jit_cache import keep_jit_cache

from ..config import Config
from . import library_packages
from .build_trees import TreeChoice
from .service_console import ServiceConsole
from .toolbox import Toolbox


def built_tree(console: ServiceConsole, root: Path, choice: TreeChoice) -> Path | None:
    """Returns the tree of *choice*, or None after naming the command to run."""
    tree = choice.directory(root)
    if tree.is_dir():
        return tree
    console.error(f"{tree} not found. Run `{choice.build_command()}` first.")
    return None


def run_environment(tools: Toolbox, cfg: Config, tree: Path) -> dict[str, str]:
    """Returns the environment a program of *tree* runs under.

    It is the build environment with the run-time folders of the packages the tree linked first
    on the search path, and the SYCL runtime's persistent cache in the tree.
    """
    env = tools.load_build_env(cfg, tree)
    library_packages.prepend_run_dirs(cfg, env, library_packages.read_run_dirs(tree))
    keep_jit_cache(env, tree)
    return env
