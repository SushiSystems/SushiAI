# test_run.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests for the choice `sa run --pick` offers: the registered examples, or every program."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest

from sushiai.services import build_trees
from sushiai.services.build_type import K_DEFAULT_TYPE
from sushiai.services.demo import demo_target
from sushiai.services.run import is_built, run, run_app

from recorded_tools import Recorded, recorded_tools, write_executable


@pytest.fixture
def examples_tree(project_root: Path) -> Path:
    """Returns a checkout whose one registered example is built beside a second program."""
    examples = project_root / "applications" / "examples"
    examples.mkdir(parents=True)
    (examples / "CMakeLists.txt").write_text("add_executable(demo demo.cpp)\n", encoding="utf-8")
    tree = build_trees.TreeChoice(K_DEFAULT_TYPE.value).directory(project_root)
    write_executable(tree / "demo")
    write_executable(tree / "zeta_tests")
    return project_root


def _run_sorted(recorded: Recorded, *, list_all: bool) -> int:
    """Runs `sa run --pick` with no memory ceiling, and returns its exit code."""
    return run(recorded.tools, sort=True, memory_limit_gb=0.0, list_all=list_all)


@pytest.mark.medium
def test_run_sort_offers_only_the_registered_examples(examples_tree):
    """`sa run --pick` numbers the example alone, so a second program cannot be picked."""
    recorded = recorded_tools(answer="2")

    assert _run_sorted(recorded, list_all=False) == 1
    assert recorded.runner.commands == []
    assert recorded.errors() == ["'2' is not a number from 1 to 1."]


@pytest.mark.medium
def test_run_sort_all_runs_the_program_picked_from_every_program(examples_tree):
    """`sa run --pick --all` numbers the second program too, and runs the one picked."""
    recorded = recorded_tools(answer="2")

    assert _run_sorted(recorded, list_all=True) == 0
    assert Path(recorded.runner.commands[0].argv[0]).stem == "zeta_tests"


@pytest.mark.medium
@pytest.mark.parametrize("start", [
    lambda tools: run(tools, "demo", memory_limit_gb=0.0),
    lambda tools: run_app(tools, "demo", "Demo", ())])
def test_the_environment_is_loaded_before_the_program_is_announced(start, examples_tree):
    """What loading the environment prints comes before the line that names the program."""
    recorded = recorded_tools()

    def load(_cfg, _tree) -> dict[str, str]:
        """Prints as the real loader does when it starts the compiler's script."""
        recorded.console.info("Loading")
        return {}

    assert start(dataclasses.replace(recorded.tools, load_build_env=load)) == 0
    said = recorded.console.texts("info")
    assert said.index("Loading") < next(
        place for place, line in enumerate(said) if line.startswith("Executing:"))


@pytest.mark.medium
@pytest.mark.parametrize("target", ["sushiai_train", "sushiai_demo_mlp"])
def test_a_program_is_not_built_outside_a_checkout(target, tmp_path, monkeypatch):
    """is_built answers False, without exiting, where there is no project at all."""
    monkeypatch.chdir(tmp_path)
    assert is_built(recorded_tools().tools, target) is False


@pytest.mark.small
def test_an_unknown_demo_names_no_program():
    """demo_target answers None for a demo that does not exist."""
    assert demo_target("no-such-demo") is None
