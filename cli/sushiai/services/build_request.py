# build_request.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds what one `sa build` was asked for.

The reasoning is in cli/README.md under "services/build.py".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from .build_trees import K_DEFAULT_CHOICE, TreeChoice


@dataclass(frozen=True, slots=True)
class BuildRequest:
    """States which tree to build and how; the settings answer what it leaves open.

    Attributes:
        choice: The tree to build.
        build_dir: The tree to build in, below the checkout; the tree of *choice* when None.
        defines: The caller's VAR=VALUE entries, which come last in the configure.
        lean: Skips tests, programs and examples, as a package is built.
        sycl_targets: The device targets of the SushiBLAS package; the recorded ones when None.
        jobs: The compile jobs; the build_jobs key when None, else the hardware threads.
        keep_going: Goes on after an error with every step that does not need the failed one.
        report: Prints and writes the measurements of the compile.
    """

    choice: TreeChoice = K_DEFAULT_CHOICE
    build_dir: str | Path | None = None
    defines: Sequence[str] = ()
    lean: bool = False
    sycl_targets: str | None = None
    jobs: int | None = None
    keep_going: bool = False
    report: bool = False
