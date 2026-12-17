# test_distributed.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests `sa build --distributed`: the SA_ENABLE_DISTRIBUTED entry and the tree it builds in."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from recorded_tools import offline_config, recorded_tools
from sushiai import cli


@pytest.mark.medium
@pytest.mark.parametrize(
    ("args", "expected"),
    [
        (["build", "--distributed"], "-DSA_ENABLE_DISTRIBUTED=ON"),
        (["build", "--no-distributed"], "-DSA_ENABLE_DISTRIBUTED=OFF"),
        (["build"], "-DSA_ENABLE_DISTRIBUTED=OFF"),
    ],
)
def test_build_command_forwards_the_distributed_option(
    project_root: Path, args: list[str], expected: str | None
) -> None:
    """The configure always carries the layer's state, so no cached value is inherited."""
    recorded = recorded_tools(offline_config())
    result = CliRunner().invoke(cli.app, args, obj=recorded.tools)
    assert result.exit_code == 0, result.output
    configure = [command for command in recorded.runner.commands if "-S" in command.argv]
    assert len(configure) == 1
    entries = [word for word in configure[0].argv if word.startswith("-DSA_ENABLE_DISTRIBUTED")]
    assert entries == [expected]
