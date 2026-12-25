# consumer_libraries.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Gives the package consumer its shared libraries as a third party would have them.

The reasoning is in cli/README.md under "services/package_check.py".
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from pathlib import Path

from sushicore.toolchain_args import vcpkg_prefix

from ..config import Config
from .service_console import ServiceConsole


def deploy_libraries(console: ServiceConsole, cfg: Config, root: Path, prefix: Path,
                     dest: Path, run_dirs: Sequence[str] = ()) -> bool:
    """Copies the shared libraries the consumer loads beside its executable; ELF needs none.

    Args:
        prefix: The install prefix; every library of its bin folder is taken.
        dest: The folder of the consumer's executable.
        run_dirs: The run-time folders of the library packages the project linked.

    Returns:
        False when a library could not be copied; the failure is already reported.
    """
    if not cfg.is_windows:
        return True

    sources = list((prefix / "bin").glob("*.dll"))
    for run_dir in run_dirs:
        sources += list(Path(run_dir).glob("*.dll"))
    # sushiruntime.dll imports hwloc, which no interface of a package names.
    if vcpkg := vcpkg_prefix(cfg, root):
        sources += list(Path(vcpkg, "bin").glob("hwloc*.dll"))

    for dll in sources:
        try:
            shutil.copy2(dll, dest / dll.name)
        except OSError as error:
            console.error(
                f"Could not copy {dll.name} to {dest}: {error}. "
                "The consumer was not run.")
            return False
    console.info(f"Deployed {len(sources)} shared libraries beside the consumer.")
    return True


def consumer_environment(cfg: Config, root: Path, env: dict[str, str],
                         run_dirs: Sequence[str] = ()) -> dict[str, str]:
    """Returns *env* without the folders that would hide a library missing beside the consumer.

    Those are vcpkg's bin and *run_dirs*. The folder of the SYCL toolchain stays, since a consumer
    built with that compiler needs its redistributables.
    """
    if not cfg.is_windows:
        return env

    dropped = {Path(entry) for entry in run_dirs}
    if vcpkg := vcpkg_prefix(cfg, root):
        dropped.add(Path(vcpkg, "bin"))
    return {key: value if key.upper() != "PATH" else os.pathsep.join(
                entry for entry in value.split(os.pathsep)
                if not entry or Path(entry) not in dropped)
            for key, value in env.items()}
