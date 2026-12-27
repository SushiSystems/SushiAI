# build.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Configures and builds a tree of SushiAI through cmake.

The reasoning is in cli/README.md under "services/build.py".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sushicore import build_admission, build_report
from sushicore.job_resolution import resolve_jobs
from sushicore.ninja_log import NinjaLogMark, mark_ninja_log
from sushicore.provision.sushi_packages import PackageError, PackageSet
from sushicore.toolchain_tree import refuse_another_toolchain
from sushicore.tree_guard import VariantClaim, refuse_unfit_tree

from ..config import Config, find_project_root
from . import library_packages
from .build_request import BuildRequest
from .build_trees import K_TREE_VARIANTS, TreeChoice
from .caller_defines import K_LEAN_DEFINES, DefineError, define_arguments
from .configure_arguments import project_arguments
from .sanitizer import sanitize_define
from .service_console import ServiceConsole
from .sycl_targets import read_sycl_targets, record_sycl_targets
from .toolbox import Toolbox


@dataclass(frozen=True, slots=True)
class _Site:
    """Where one build works.

    Attributes:
        root: The project root.
        cfg: The resolved configuration.
        choice: What the tree is built as.
        tree: The tree that is configured and compiled.
        environment: The environment cmake and the compiler run under.
    """

    root: Path
    cfg: Config
    choice: TreeChoice
    tree: Path
    environment: dict[str, str]


def build(tools: Toolbox, request: BuildRequest) -> int:
    """Configures and builds the tree *request* names; a malformed -D entry returns 2.

    Raises:
        sushicore.errors.ConfigError: The tree was configured as another build type or with
            another toolchain, or a -D entry sets CMAKE_BUILD_TYPE.
        sushicore.build_admission.BuildStoppedError: The gate's stop file exists.
    """
    console = tools.console
    console.header("Project Build")
    K_TREE_VARIANTS.refuse_defines(request.defines)
    root, cfg = find_project_root(), tools.load_config()
    choice = request.choice.built_with(cfg.toolchain, cfg.runs_on)
    try:
        define_args = define_arguments([
            *(K_LEAN_DEFINES if request.lean else ()), *request.defines,
            *sanitize_define(choice.sanitizer), *K_TREE_VARIANTS.defines(choice.features)])
    except DefineError as error:
        console.error(str(error))
        return 2

    tree = choice.directory(root, request.build_dir)
    _refuse_tree(tools, cfg, root, tree, choice, request)
    console.info(f"SYCL toolchain: {cfg.toolchain} ({cfg.resolved_compiler(root)})")
    site = _Site(root, cfg, choice, tree, tools.load_build_env(cfg, tree))
    fresh = tools.driver.needs_configure(tree, cfg.generator, root=root)
    console.info(f"Configuring CMake... (type={choice.build_type.value})" if fresh
                 else "Reconfiguring in place...")

    targets = (request.sycl_targets if request.sycl_targets is not None
               else read_sycl_targets(tree))
    try:
        packages = library_packages.resolve(console, cfg, root, choice, targets)
    except PackageError as error:
        console.error(str(error))
        return 1
    code = _configure(tools, site, packages, define_args)
    if code != 0:
        return code
    record_sycl_targets(tree, targets)
    return _compile(tools, site, request.jobs, request.keep_going, request.report)


def _refuse_tree(tools: Toolbox, cfg: Config, root: Path, tree: Path, choice: TreeChoice,
                 request: BuildRequest) -> None:
    """Refuses a *tree* CMake cannot turn into the one *choice* names.

    A tree the caller named claims no variant by its name.
    """
    claim = None if request.build_dir is not None else VariantClaim(
        K_TREE_VARIANTS, choice.features, choice.clean_command())
    refuse_unfit_tree(tools.driver, tree, build_type=choice.cmake_type,
                      generator=cfg.generator, source=root, program="sa",
                      defines=request.defines, variant=claim)
    refuse_another_toolchain(tree, cfg.toolchain)


def _configure(tools: Toolbox, site: _Site, packages: PackageSet,
               define_args: Sequence[str]) -> int:
    """Configures the tree against *packages* and returns CMake's exit code.

    The folders the packages load from go first on the search path of the environment, and are
    recorded in the tree. *define_args* come last, so no default outranks a caller's -D.
    """
    cfg, tree = site.cfg, site.tree
    run_dirs = packages.run_dirs(cfg.platform)
    library_packages.K_RUN_DIRS.prepend(site.environment, run_dirs, cfg.is_windows)
    launchers = build_admission.launcher_defines(tree, build_admission.compiler_cache(cfg.ccache_exe))
    code = tools.driver.configure(
        [tools.driver.cmake(cfg), "-S", str(site.root), "-B", str(tree), "-G", cfg.generator,
         f"-DCMAKE_BUILD_TYPE={site.choice.cmake_type}",
         *project_arguments(cfg, site.root, packages),
         *(f"-D{entry}" for entry in launchers), *define_args],
        cwd=site.root, env=site.environment)
    if code != 0:
        tools.console.error("CMake configure failed.")
        return code
    library_packages.K_RUN_DIRS.save(tree, run_dirs)
    return 0


def _compile(tools: Toolbox, site: _Site, jobs: int | None, keep_going: bool,
             report: bool) -> int:
    """Compiles the configured tree and returns the exit code."""
    console, cfg = tools.console, site.cfg
    console.info("Building...")
    mark = mark_ninja_log(site.tree)
    code = tools.driver.compile(
        cfg, site.tree, cwd=site.root, env=site.environment, config=site.choice.cmake_type,
        jobs=resolve_jobs(jobs, cfg.build_jobs, build_admission.hardware_threads),
        keep_going=keep_going)
    if report:
        _print_report(console, site.tree, mark)
    if code == 0:
        console.success("Build completed successfully!")
    else:
        console.error("Build failed.")
    return code


def _print_report(console: ServiceConsole, tree: Path, mark: NinjaLogMark) -> None:
    """Prints the measurements of the compile that wrote to the log of *tree* after *mark*."""
    measured = build_report.of_build(tree, mark, build_admission.state_dir(tree))
    for line in measured.lines():
        console.info(line)
    console.info(f"Report: {measured.write(tree)}")
