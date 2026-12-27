# package_check.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Installs SushiAI and builds, links and runs a consumer against the install.

The reasoning is in cli/README.md under "services/package_check.py".
"""

from __future__ import annotations

import shutil
from pathlib import Path

from sushicore import build_admission
from sushicore.build_purpose import Purpose
from sushicore.build_tree import K_DEFAULT_BUILD_TYPE
from sushicore.cmake_cache import cached_value
from sushicore.job_resolution import resolve_jobs
from sushicore.provision.sushi_packages import PackageError, PackageSet

from ..config import Config
from . import discovery, library_packages
from .configure_arguments import consumer_arguments
from .consumer_libraries import consumer_environment, deploy_libraries
from .distributed import K_DISTRIBUTED_VARIABLE
from .sanitizer import Sanitizer
from .service_console import ServiceConsole
from .sycl_targets import read_sycl_targets
from .toolbox import Toolbox

#: The consumer's project, below the checkout, and the program it builds.
K_CONSUMER_SOURCE = Path("tests") / "package"
K_CONSUMER_PROGRAM = "sushiai_package_consumer"


def check_package(tools: Toolbox, cfg: Config, root: Path, tree: Path,
                  env: dict[str, str], sanitizer: Sanitizer | None = None,
                  purpose: Purpose = Purpose.THIS_MACHINE) -> int:
    """Installs *tree* and builds and runs `tests/package/` against it, as a consumer would.

    The prefix and the consumer lie in the tree, so `sa clean` removes them.

    Args:
        sanitizer: The set `sa build` made the tree with, which chose the packages it links.
        purpose: The machines `sa build` made the tree for, which chose them too.

    Returns:
        0 when the consumer builds and runs, non-zero otherwise.
    """
    console = tools.console
    build_type = cached_value(tree, "CMAKE_BUILD_TYPE") or K_DEFAULT_BUILD_TYPE
    prefix, consumer = tree / "package" / "prefix", tree / "package" / "consumer"

    # The prefix and the consumer directory start from nothing; see cli/README.md.
    if not all(_remove_folder(console, stale) for stale in (prefix, consumer)):
        return 1

    console.info(f"Installing to {prefix}...")
    code = tools.runner.run([tools.driver.cmake(cfg), "--install", str(tree),
                             "--prefix", str(prefix), "--config", build_type], root, env)
    if code != 0:
        console.error("Install failed; the package could not be staged.")
        return code

    try:
        packages = library_packages.resolve(
            cfg, root, build_type.lower(), cfg.resolved_compiler(root),
            cached_value(tree, K_DISTRIBUTED_VARIABLE) == "ON", read_sycl_targets(tree),
            console.info, console.warn, sanitizer, purpose)
    except PackageError as error:
        console.error(str(error))
        return 1
    return (_build_consumer(tools, cfg, root, consumer, build_type,
                            consumer_arguments(cfg, root, packages, prefix), env)
            or _run_consumer(tools, cfg, root, consumer, prefix, packages, env))


def _remove_folder(console: ServiceConsole, path: Path) -> bool:
    """Removes the folder *path* and returns whether it is gone, reporting a failure."""
    try:
        shutil.rmtree(path)
    except FileNotFoundError:
        return True
    except OSError as error:
        console.error(
            f"Could not remove {path}: {error}. "
            "Close the program that holds it open and run the command again.")
        return False
    return True


def _build_consumer(tools: Toolbox, cfg: Config, root: Path, consumer: Path, build_type: str,
                    arguments: list[str], env: dict[str, str]) -> int:
    """Configures and compiles the consumer in *consumer* and returns the first failing code."""
    console, driver = tools.console, tools.driver
    console.info("Configuring the out-of-tree consumer...")
    code = driver.configure(
        [driver.cmake(cfg), "-S", str(root / K_CONSUMER_SOURCE), "-B", str(consumer),
         "-G", cfg.generator,
         # The consumer leaves some shared toolchain flags unread; see cli/README.md.
         "--no-warn-unused-cli",
         f"-DCMAKE_BUILD_TYPE={build_type}", *arguments],
        cwd=root, env=env)
    if code != 0:
        console.error(
            "The consumer could not configure against the installed package.\n"
            "  - a FATAL_ERROR above about leaked flags means the exported "
            "interface carries development-only options; see "
            "cmake/SushiAIBuildPolicy.cmake.\n"
            "  - a failed find_dependency means a library package is missing from "
            "the folders handed to the configure.")
        return code

    console.info("Building the consumer...")
    code = driver.compile(cfg, consumer, cwd=root, env=env, config=build_type,
                          jobs=resolve_jobs(None, cfg.build_jobs, build_admission.hardware_threads))
    if code != 0:
        console.error(
            "The consumer failed to compile against the installed headers.\n"
            "  - a missing header means it is either not covered by "
            "install(DIRECTORY) in cmake/SushiAIModule.cmake, or not reachable from "
            "the modules/layers/umbrella/include/SushiAI/SushiAI.hpp umbrella.")
    return code


def _run_consumer(tools: Toolbox, cfg: Config, root: Path, consumer: Path, prefix: Path,
                  packages: PackageSet, env: dict[str, str]) -> int:
    """Puts the libraries beside the consumer's program, runs it and returns its exit code."""
    console, run_dirs = tools.console, packages.run_dirs(cfg.platform)
    program = discovery.match_by_name(consumer, K_CONSUMER_PROGRAM)
    if program is None:
        console.error("Built the consumer but could not find its executable.")
        return 1
    if not deploy_libraries(console, cfg, root, prefix, program.parent, run_dirs):
        return 1

    console.info(f"Executing: {program.name}")
    code = tools.runner.run([str(program)], consumer,
                            consumer_environment(cfg, root, env, run_dirs))
    if code == 0:
        console.success("Package consumer built and ran against the install prefix.")
    else:
        console.error(
            "The package consumer failed at runtime.\n"
            "  - exit code 0xC0000135 (-1073741515) means the loader could not "
            "find a DLL, not that the package is broken: something in the "
            "install's import graph is not staged by deploy_libraries.")
    return code
