# testing.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs SushiAI's tests: the CTest ones, the CLI's own and the package check.

The reasoning is in cli/README.md under "services/testing.py".
"""

from __future__ import annotations

import sys
from pathlib import Path

from sushicore.build_purpose import Purpose, choose_purpose
from sushicore.testing import ModuleTests, TestLabel, run_tests, select_labels
from sushicore.testing.program_runner import ProgramRunner

from ..config import PROFILE, Config, find_project_root
from .build_trees import TreeChoice
from .build_type import K_DEFAULT_TYPE, BuildType
from .built_tree import built_tree, run_environment
from .memory_ceiling import enter_memory_limit
from .package_check import check_package
from .sanitizer import Sanitizer
from .suite import K_CLI_MARKERS, K_SUITE_LABELS, Suite
from .toolbox import Toolbox


def test(tools: Toolbox, suite: Suite = Suite.gating, filter: str | None = None, repeat: int = 0,
         memory_limit_gb: float | None = None, cli: bool = False,
         jobs: int | None = None, build_type: BuildType = K_DEFAULT_TYPE,
         sanitizer: Sanitizer | None = None, distributed: bool = False,
         runs_on: Purpose | None = None) -> int:
    """Runs the tests of *suite* in the tree of *build_type* and *sanitizer*.

    `Suite.package` installs the tree and builds a consumer in place of CTest, and *cli* runs the
    CLI's own tests, which need no tree.
    """
    console = tools.console
    console.header("Project Test")
    root = find_project_root()
    if cli:
        return _test_cli(tools, root, suite)
    cfg = tools.load_config()
    purpose = choose_purpose("test", cfg.runs_on, runs_on)
    tree = built_tree(console, root, TreeChoice(
        build_type.value, sanitizer, distributed, cfg.toolchain, purpose))
    if tree is None:
        return 1

    env = run_environment(tools, cfg, tree)
    if not enter_memory_limit(console, memory_limit_gb):
        return 2

    if suite is Suite.package:
        if filter or repeat or jobs is not None:
            # All three are ctest knobs, and this suite runs no ctest.
            console.error("--filter, --repeat and --jobs do not apply to the package suite.")
            return 2
        return check_package(tools, cfg, root, tree, env, sanitizer, purpose)

    if suite is Suite.all:
        console.info(
            "'all' covers every CTest test. The package suite is not among them "
            "(it builds a separate project): run `sa test --label package`.")
    # all and large name the large tests on purpose, so they are the two that lift its filter rule.
    labels = K_SUITE_LABELS[suite] if suite is not Suite.all else (TestLabel.QUARANTINED,)
    return run_tests(_module_tests(tools, cfg, root, tree, env),
                     select_labels(labels, every_size=suite is Suite.all), name_filter=filter,
                     repeat=repeat, jobs=jobs, every_size=suite in (Suite.all, Suite.large),
                     time_limits=sanitizer in (None, Sanitizer.none))


def _module_tests(tools: Toolbox, cfg: Config, root: Path, tree: Path,
                  env: dict[str, str]) -> ModuleTests:
    """Returns how the shared test command reaches the tests of *tree*."""
    return ModuleTests(
        profile=PROFILE, project_root=lambda: root, console=lambda: tools.console,
        build_tree=lambda: tree, run=tools.runner.run,
        run_ctest=lambda directory, **options: tools.driver.ctest_run(
            cfg, directory, env, **options),
        run_program=ProgramRunner(tree, tools.runner.run, env),
        rebuilt=lambda directory: tools.driver.tree_is_current(cfg, directory, env),
        configured_jobs=lambda: cfg.build_jobs)


def _test_cli(tools: Toolbox, root: Path, suite: Suite) -> int:
    """Runs the pytest tests of this CLI that *suite* selects and returns pytest's code.

    `all` runs every CLI test; `package` has no CLI tests and returns 2.
    """
    if suite is Suite.package:
        tools.console.error("--cli takes a size label, not package.")
        return 2
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if suite is not Suite.all:
        cmd += ["-m", K_CLI_MARKERS[suite]]
    return tools.runner.run(cmd, root / "cli")
