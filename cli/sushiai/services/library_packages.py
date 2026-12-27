# library_packages.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Takes the Sushi libraries `sa` links as built packages and puts their run-time folders on the path.

The reasoning is in cli/README.md under "services/library_packages.py".
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from sushicore.provision.sushi_packages import PackageRules, PackageSet, RunDirs

from ..config import Config
from .build_trees import K_PURPOSE_SWITCH, TreeChoice
from .service_console import ServiceConsole
from .sycl_targets import sycl_targets_define

#: The library that takes the device target list, and the flag that carries it.
K_BLAS = "sushiblas"
K_DEFINE_FLAG = "-D"

#: The libraries that follow the purpose, the distribution module and the ThreadSanitizer of a tree.
K_PACKAGE_RULES = PackageRules(K_PURPOSE_SWITCH, distributed=("sushiruntime", K_BLAS),
                               thread_by_flag=("sushilog", "sushiprofiler", K_BLAS),
                               thread_by_type=("sushiruntime",))

#: The run-time folders of the packages a tree linked, kept in the tree for the commands that run it.
K_RUN_DIRS = RunDirs.for_module("sushiai")


def package_options(choice: TreeChoice, sycl_targets: str = "") -> Mapping[str, tuple[str, ...]]:
    """Return the extra `build` arguments each library takes for the tree *choice* names.

    A device target list becomes ``-D SB_SYCL_TARGETS=<list>`` of the SushiBLAS package, so another
    list is another package and an equal one is reused.
    """
    options = dict(K_PACKAGE_RULES.options(choice))
    if sycl_targets:
        options[K_BLAS] = (*options.get(K_BLAS, ()), K_DEFINE_FLAG,
                           *sycl_targets_define(sycl_targets))
    return options


def resolve(console: ServiceConsole, cfg: Config, root: Path, choice: TreeChoice,
            sycl_targets: str = "") -> PackageSet:
    """Return a built package of SushiLog, SushiProfiler, SushiRuntime and SushiBLAS.

    A missing package is built once through the library's own CLI, with the compiler of *cfg*.

    Args:
        console: Prints one ``reused`` or ``built`` line per library, and the resolver's warnings.
        choice: The tree that links the packages.
        sycl_targets: The ahead-of-time device targets of the SushiBLAS package, or ''.

    Raises:
        sushicore.provision.sushi_packages.PackageError: A package cannot be chosen.
    """
    return cfg.sushi_packages(root, K_PACKAGE_RULES.build_type(choice),
                              package_options(choice, sycl_targets), report=console.info,
                              warn=console.warn, compiler=cfg.resolved_compiler(root),
                              gpus=K_PACKAGE_RULES.gpus(choice))
