# clean_target.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names what the shared `clean` command acts on."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sushicore.cmake_driver import CMakeDriver

from ..config import find_project_root
from .service_console import ServiceConsole
from .toolbox import Toolbox


@dataclass(frozen=True)
class CleanTarget:
    """What the shared `clean` command acts on: the checkout, where it prints, driver and toolchain."""

    root: Path
    console: ServiceConsole
    driver: CMakeDriver
    toolchain: str


def clean_target(tools: Toolbox) -> CleanTarget:
    """Returns the checkout `sa` runs in, with the console, the driver and the toolchain of *tools*."""
    return CleanTarget(find_project_root(), tools.console, tools.driver,
                       tools.load_config().toolchain)
