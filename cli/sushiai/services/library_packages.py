# library_packages.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Takes the Sushi libraries `sa` links as built packages and puts their run-time folders on the path.

The reasoning is in cli/README.md under "services/library_packages.py".
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from sushicore.build_purpose import Purpose
from sushicore.build_tree import package_build_type
from sushicore.provision.sushi_packages import PackageSet, RunDirs
from sushicore.provision.sushi_packages.package_request import no_gpus

from ..config import Config
from .build_trees import K_PURPOSE_SWITCH, TreeChoice
from .sanitizer import Sanitizer
from .service_console import ServiceConsole
from .sycl_targets import sycl_targets_define

#: The file of a build tree that names the run-time folders of the packages it linked.
K_RUN_DIRS_FILE = ".sushiai_package_dirs.json"

#: The libraries whose package is built with the distributed layer when SushiAI is.
K_DISTRIBUTED_LIBRARIES = ("sushiruntime", "sushiblas")
K_DISTRIBUTED_FLAG = "--distributed"

#: The library that takes the device target list, and the flag that carries it.
K_BLAS = "sushiblas"
K_DEFINE_FLAG = "-D"

#: The library whose CLI takes ThreadSanitizer as its build type rather than as a flag.
K_RUNTIME = "sushiruntime"

#: The libraries whose CLI takes the sanitizer as ``--sanitize thread``.
K_SANITIZE_FLAG_LIBRARIES = ("sushilog", "sushiprofiler", "sushiblas")

#: The package build type of a ThreadSanitizer tree; TSan needs the symbols to name a race.
K_THREAD_PACKAGE_TYPE = "relwithdebinfo"


def package_options(choice: TreeChoice, sycl_targets: str = "") -> Mapping[str, tuple[str, ...]]:
    """Return the extra `build` arguments each library takes for the tree *choice* names.

    The distribution module needs the distributed layer of SushiRuntime and the cluster module of
    SushiBLAS, so ``--distributed`` of SushiAI becomes ``--distributed`` of both packages. A
    device target list becomes ``-D SB_SYCL_TARGETS=<list>`` of the SushiBLAS package, so another
    list is another package and an equal one is reused. A ThreadSanitizer tree needs the four
    packages built with it, because TSan cannot see a synchronisation edge that runs through an
    uninstrumented library: SushiLog, SushiProfiler and SushiBLAS take ``--sanitize thread`` and
    SushiRuntime takes ``--type tsan``, which follows the ``--type`` the builder already passed.
    The packages of the libraries that hold kernels are built for the purpose of the tree.
    """
    options: dict[str, tuple[str, ...]] = dict(
        K_PURPOSE_SWITCH.library_options(choice.purpose))
    if choice.distributed:
        for name in K_DISTRIBUTED_LIBRARIES:
            options[name] = (*options.get(name, ()), K_DISTRIBUTED_FLAG)
    if sycl_targets:
        define = (K_DEFINE_FLAG, *sycl_targets_define(sycl_targets))
        options[K_BLAS] = (*options.get(K_BLAS, ()), *define)
    if choice.sanitizer is Sanitizer.thread:
        for name in K_SANITIZE_FLAG_LIBRARIES:
            options[name] = (*options.get(name, ()), "--sanitize", "thread")
        options[K_RUNTIME] = (*options.get(K_RUNTIME, ()), "--type", "tsan")
    return options


def package_type(choice: TreeChoice) -> str:
    """Return the build type the packages of the tree *choice* names are built as.

    A ThreadSanitizer tree takes :data:`K_THREAD_PACKAGE_TYPE`; any other tree takes
    :func:`sushicore.build_tree.package_build_type` of its type and whether it is sanitized.
    """
    if choice.sanitizer is Sanitizer.thread:
        return K_THREAD_PACKAGE_TYPE
    return package_build_type(choice.build_type.value,
                              choice.sanitizer not in (None, Sanitizer.none))


def package_gpus(purpose: Purpose) -> Callable[[], str] | None:
    """Return what names the GPUs of the packages: nothing for any machine, whose list is theirs.

    None lets the resolver ask for the devices of this machine.
    """
    return no_gpus if purpose is Purpose.ANY_MACHINE else None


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
    return cfg.sushi_packages(root, package_type(choice), package_options(choice, sycl_targets),
                              report=console.info, warn=console.warn,
                              compiler=cfg.resolved_compiler(root),
                              gpus=package_gpus(choice.purpose))


#: The run-time folders of the packages a tree linked, kept in the tree for the commands that run it.
_RUN_DIRS = RunDirs(K_RUN_DIRS_FILE)


def record_run_dirs(tree: Path, dirs: Sequence[str]) -> None:
    """Write the run-time folders of the packages *tree* linked, for the commands that run it."""
    _RUN_DIRS.save(tree, dirs)


def read_run_dirs(tree: Path) -> list[str]:
    """Return the folders :func:`record_run_dirs` wrote for *tree*, none when it wrote none."""
    return _RUN_DIRS.read(tree)


def prepend_run_dirs(cfg: Config, env: dict[str, str], dirs: Sequence[str]) -> None:
    """Put *dirs* first on the search path of *env*, where a binary finds the package libraries."""
    _RUN_DIRS.prepend(env, dirs, cfg.is_windows)
