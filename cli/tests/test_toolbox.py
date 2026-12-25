# test_toolbox.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the runner of the toolbox a real command uses."""

from __future__ import annotations

import subprocess

import pytest

from sushiai.services.toolbox import default_toolbox


@pytest.mark.medium
def test_an_interrupted_child_ends_in_exit_code_130(tmp_path, monkeypatch):
    """Ctrl+C while a child runs becomes exit code 130, not an exception."""
    def interrupt(*_args, **_kwargs):
        """Raises what Ctrl+C raises in the parent."""
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupt)
    assert default_toolbox().runner.run(["sushiai_example"], tmp_path) == 130
