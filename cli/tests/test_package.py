# test_package.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests for `sa build --build-dir --lean` and `sa package` registration."""

from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from sushiai.cli import app
from sushicore.provision.sushi_packages import PackageSet
from sushiai.services import build as build_svc
from sushiai.services.build_type import BuildType
from recorded_tools import recorded_tools


@pytest.mark.small
def test_package_command_is_registered():
    """`sa package --help` prints the package options sushicore expects."""
    result = CliRunner().invoke(app, ["package", "--help"])
    assert result.exit_code == 0
    assert "--build-dir" in result.output
    assert "--prefix" in result.output
    assert "--no-archive" in result.output
    assert "--force" in result.output
    assert "--runs-on" in result.output


@pytest.mark.small
def test_build_help_exposes_build_dir_and_lean():
    """`sa build --help` lists --build-dir and --lean for package builders."""
    result = CliRunner().invoke(app, ["build", "--help"])
    assert result.exit_code == 0
    assert "--build-dir" in result.output
    assert "--lean" in result.output


@pytest.mark.medium
def test_build_lean_and_build_dir_forward_defines(project_root: Path, monkeypatch):
    """`build(..., build_dir=..., lean=True)` targets the custom tree with tests/apps off."""
    recorded = recorded_tools()
    monkeypatch.setattr(build_svc, "find_project_root", lambda: project_root)
    monkeypatch.setattr(
        build_svc.library_packages, "resolve",
        lambda *_args, **_kwargs: PackageSet((), ()),
    )

    rc = build_svc.build(
        recorded.tools, BuildType.release,
        build_dir="build/pkg-test", lean=True,
    )
    assert rc == 0
    configure_cmd = recorded.runner.commands[0].argv
    assert str(project_root / "build" / "pkg-test") in configure_cmd
    assert "-DSA_BUILD_TESTS=OFF" in configure_cmd
    assert "-DSA_BUILD_APPLICATIONS=OFF" in configure_cmd
    assert "-DSA_BUILD_IMPORTER=ON" in configure_cmd
    assert "-DSA_INSTALL_RUNTIME=ON" in configure_cmd
