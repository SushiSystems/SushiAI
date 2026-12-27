# run.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs a built program of SushiAI under the environment of its tree."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sushicore.build_purpose import Purpose, choose_purpose
from sushicore.errors import ProjectRootNotFoundError
from sushicore.example_catalog import ExampleCatalog

from ..config import find_project_root
from . import discovery
from .build_trees import TreeChoice
from .build_type import K_DEFAULT_TYPE, BuildType
from .built_tree import built_tree, run_environment
from .memory_ceiling import enter_memory_limit
from .sanitizer import Sanitizer
from .toolbox import Toolbox


def run(tools: Toolbox, target: str | None = None, sort: bool = False,
        app_args: list[str] | None = None, memory_limit_gb: float | None = None,
        build_type: BuildType = K_DEFAULT_TYPE, sanitizer: Sanitizer | None = None,
        list_all: bool = False, distributed: bool = False,
        runs_on: Purpose | None = None) -> int:
    """Runs an executable of the tree of *build_type* and *sanitizer*, forwarding *app_args*."""
    console = tools.console
    console.header("Project Run")
    root = find_project_root()
    cfg = tools.load_config()
    tree = built_tree(
        console, root, TreeChoice(build_type.value, sanitizer, distributed, cfg.toolchain,
                                  choose_purpose("run", cfg.runs_on, runs_on)))
    if tree is None:
        return 1

    env = run_environment(tools, cfg, tree)
    exe = discovery.resolve(tree, console, examples=ExampleCatalog.in_project(root),
                            target=target, sort=sort, default=cfg.target_bin, list_all=list_all)
    if exe is None:
        return 1

    if not enter_memory_limit(console, memory_limit_gb):
        return 2
    return _execute(tools, root, exe, app_args or (), env)


def run_app(tools: Toolbox, target: str, title: str, app_args: Sequence[str],
            distributed: bool = False, runs_on: Purpose | None = None) -> int:
    """Runs the built program *target* of the default or the distributed tree with *app_args*.

    Returns:
        1 when the tree or the program is missing, otherwise the program's own exit code.
    """
    console = tools.console
    console.header(title)
    root = find_project_root()
    cfg = tools.load_config()
    tree = built_tree(
        console, root,
        TreeChoice(K_DEFAULT_TYPE.value, distributed=distributed, toolchain=cfg.toolchain,
                   purpose=choose_purpose("run", cfg.runs_on, runs_on)))
    if tree is None:
        return 1

    exe = discovery.match_by_name(tree, target)
    if exe is None:
        console.error(f"'{target}' is not built. Run `sa build` first.")
        return 1
    return _execute(tools, root, exe, app_args, run_environment(tools, cfg, tree))


def is_built(tools: Toolbox, target: str) -> bool:
    """Returns whether the executable *target* exists in the default tree of the chosen toolchain."""
    try:
        root = find_project_root()
    except ProjectRootNotFoundError:
        return False
    cfg = tools.load_config()
    tree = TreeChoice(K_DEFAULT_TYPE.value, toolchain=cfg.toolchain,
                      purpose=choose_purpose("run", cfg.runs_on)).directory(root)
    return tree.is_dir() and discovery.match_by_name(tree, target) is not None


def _execute(tools: Toolbox, root: Path, exe: Path, app_args: Sequence[str],
             env: dict[str, str]) -> int:
    """Runs *exe* from the checkout *root* under *env* and returns its exit code."""
    tools.console.info(f"Executing: {exe.name}")
    tools.console.console.print(f"[muted]{exe}[/muted]")
    return tools.runner.run([str(exe), *app_args], root, env)
