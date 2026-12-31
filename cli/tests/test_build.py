# test_build.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests what `sa build` refuses before it touches a tree."""

from __future__ import annotations

from pathlib import Path

import pytest
from sushicore.errors import ConfigError
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from typer.testing import CliRunner

from sushiai import cli
from sushiai.services.build import build
from sushiai.services.build_request import BuildRequest

from recorded_tools import Recorded, offline_config, recorded_tools


@pytest.fixture
def recorded() -> Recorded:
    """Returns a toolbox that records its console and its commands."""
    return recorded_tools()


@pytest.fixture
def tree(project_root: Path) -> Path:
    """Returns a project root that holds the default build tree and a file beside it."""
    (project_root / "build" / f"{K_DEFAULT_TOOLCHAIN}-debug").mkdir(parents=True)
    (project_root / "build" / "CMakeCache.txt").write_text("", encoding="utf-8")
    return project_root


@pytest.mark.medium
def test_build_rejects_a_malformed_define_before_it_touches_the_tree(recorded, tree):
    """`sa build -D BAD` exits 2 and leaves build/ as it was."""
    assert build(recorded.tools, BuildRequest(defines=["SA_BUILD_TESTS"])) == 2
    assert recorded.runner.commands == []
    assert (tree / "build" / "CMakeCache.txt").is_file()
    assert "SA_BUILD_TESTS" in recorded.errors()[0]


@pytest.mark.medium
def test_build_refuses_a_tree_of_another_generator_and_keeps_it(recorded, tree):
    """`sa build` never removes a tree: another generator stops it, naming `sa clean`."""
    default = tree / "build" / f"{K_DEFAULT_TOOLCHAIN}-debug"
    (default / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Another Generator\n",
                                            encoding="utf-8")
    (default / "object.o").write_text("", encoding="utf-8")

    with pytest.raises(ConfigError) as refused:
        build(recorded.tools, BuildRequest())

    assert "`sa clean`" in str(refused.value)
    assert recorded.runner.commands == []
    assert (default / "object.o").is_file()


@pytest.mark.medium
@pytest.mark.parametrize(("flags", "keeps_going"), [((), False), (("--keep-going",), True)])
def test_build_goes_on_after_an_error_only_when_asked(project_root, flags, keeps_going):
    """`sa build --keep-going` hands the wish to the compile, and a plain build does not."""
    tree = project_root / "build" / f"{K_DEFAULT_TOOLCHAIN}-debug"
    tree.mkdir(parents=True)
    (tree / "CMakeCache.txt").write_text("CMAKE_GENERATOR:INTERNAL=Ninja\n", encoding="utf-8")
    recorded = recorded_tools(offline_config())

    result = CliRunner().invoke(cli.app, ["build", *flags], obj=recorded.tools)

    assert result.exit_code == 0, result.output
    compile_ = recorded.commands_with("--build")[0].argv
    assert (compile_[-3:] == ("--", "-k", "0")) is keeps_going
