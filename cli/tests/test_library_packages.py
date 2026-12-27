# test_library_packages.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests that `sa` consumes the Sushi libraries as packages and puts their folders on the path."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import pytest
from sushicore import build_admission
from sushicore.build_admission import BuildStoppedError
from sushicore.build_purpose import Purpose
from sushicore.errors import ConfigError
from sushicore.proc_memory import RecordedCommand, RecordingRunner

from recorded_tools import (
    OfflinePackages, Recorded, offline_config, recorded_tools, write_executable)
from sushiai.config import Config
from sushiai.services import library_packages
from sushiai.services.build import build
from sushiai.services.build_request import BuildRequest
from sushiai.services.build_trees import TreeChoice
from sushiai.services.build_type import BuildType
from sushiai.services.built_tree import run_environment
from sushiai.services.consumer_libraries import consumer_environment, deploy_libraries
from sushiai.services.package_check import check_package
from sushiai.services.run import run_app
from sushiai.services.sanitizer import Sanitizer


K_RUNTIME_CONFIG = "/store/sushiruntime/abc/prefix/lib/cmake/SushiRuntime"
K_BLAS_CONFIG = "/store/sushiblas/def/prefix/lib/cmake/SushiBLAS"
K_RUN_DIRS = ["/store/sushiruntime/abc/prefix/lib", "/store/sushiblas/def/prefix/lib"]
K_DEFINITIONS = [f"-DSushiBLAS_DIR={K_BLAS_CONFIG}", f"-DSushiRuntime_DIR={K_RUNTIME_CONFIG}"]
K_ENVIRONMENT = {"LD_LIBRARY_PATH": "/old"}


class _ConsumerBuildingRunner(RecordingRunner):
    """A runner whose build of the package consumer leaves the consumer's executable behind."""

    def run(self, cmd, cwd, env=None) -> int:
        """Records *cmd*, and writes the consumer program when *cmd* builds the consumer."""
        if "--build" in cmd and Path(cmd[cmd.index("--build") + 1]).name == "consumer":
            write_executable(Path(cmd[cmd.index("--build") + 1]) / "sushiai_package_consumer")
        return super().run(cmd, cwd, env)


#: A release build that asks for nothing else.
K_RELEASE = BuildRequest(TreeChoice(BuildType.release))


def _tree(root: Path, build_type: BuildType = BuildType.release) -> Path:
    """Returns the default build tree of *build_type* under *root*."""
    return TreeChoice(build_type).directory(root)


def _recorded(refuse: bool = False, runner_type=RecordingRunner):
    """Returns a configuration whose closure resolves, or is refused, and the tools over it."""
    cfg = offline_config(packages=OfflinePackages(K_DEFINITIONS, K_RUN_DIRS), refuse=refuse)
    return cfg, recorded_tools(cfg, K_ENVIRONMENT, runner_type)


@pytest.fixture
def parts(project_root):
    """Returns a scratch checkout, its configuration and the recorded tools over them."""
    cfg, recorded = _recorded()
    return project_root, cfg, recorded


def _configures(recorded: Recorded) -> list[RecordedCommand]:
    """Returns the cmake configure commands that ran, in order."""
    return [command for command in recorded.runner.commands
            if "-S" in command.argv and "-B" in command.argv]


def _compiles(recorded: Recorded) -> list[RecordedCommand]:
    """Returns the cmake build commands that ran, in order."""
    return recorded.commands_with("--build")


def _jobs_of(command: RecordedCommand) -> int:
    """Returns the --parallel count of a cmake build command."""
    return int(command.argv[command.argv.index("--parallel") + 1])


def _configured_tree(root: Path, build_type: BuildType = BuildType.release) -> Path:
    """Returns a tree of *build_type* that holds a generated build, so a build reuses it."""
    tree = _tree(root, build_type)
    tree.mkdir(parents=True)
    (tree / "build.ninja").write_text("", encoding="utf-8")
    return tree


@pytest.mark.small
@pytest.mark.parametrize(("build_type", "sanitizer", "expected"), [
    (BuildType.debug, None, "release"),
    (BuildType.release, None, "release"),
    (BuildType.relwithdebinfo, None, "relwithdebinfo"),
    (BuildType.relwithdebinfo, Sanitizer.none, "relwithdebinfo"),
    (BuildType.relwithdebinfo, Sanitizer.address_undefined, "release"),
    (BuildType.debug, Sanitizer.thread, "relwithdebinfo"),
])
def test_a_tree_links_the_package_type_sushicore_names_for_it(build_type, sanitizer, expected):
    """A sanitized tree links Release packages; only TSan needs the symbols, to name a race."""
    assert library_packages.package_type(TreeChoice(build_type, sanitizer)) == expected


@pytest.mark.small
def test_distributed_becomes_the_distributed_option_of_both_packages():
    """--distributed reaches both packages, and no distributed option reaches neither."""
    assert library_packages.package_options(TreeChoice(distributed=True)) == {
        "sushiruntime": ("--distributed",), "sushiblas": ("--distributed",)}
    assert library_packages.package_options(TreeChoice()) == {}


@pytest.mark.small
def test_a_build_for_any_machine_asks_the_same_of_the_libraries_with_kernels():
    """The purpose reaches both packages beside the other options, and this machine adds nothing."""
    any_machine = ("--runs-on", "any-machine")
    choice = TreeChoice(distributed=True, runs_on=Purpose.ANY_MACHINE)
    assert library_packages.package_options(choice, "spir64") == {
        "sushiruntime": (*any_machine, "--distributed"),
        "sushiblas": (*any_machine, "--distributed", "-D", "SB_SYCL_TARGETS=spir64")}
    assert library_packages.package_options(TreeChoice(runs_on=Purpose.THIS_MACHINE)) == {}
    assert library_packages.package_gpus(Purpose.ANY_MACHINE)() == ""
    assert library_packages.package_gpus(Purpose.THIS_MACHINE) is None


@pytest.mark.medium
@pytest.mark.parametrize(("asked", "setting", "tree", "state"), [
    (None, "", "default-release", "OFF"),
    (Purpose.ANY_MACHINE, "", "any-machine-release", "ON"),
    (None, "any-machine", "any-machine-release", "ON"),
    (Purpose.THIS_MACHINE, "any-machine", "default-release", "OFF"),
])
def test_a_build_configures_the_tree_of_its_purpose(parts, asked, setting, tree, state):
    """The option outranks the setting, and the tree, the CMake variable and the packages follow."""
    root, cfg, recorded = parts
    cfg.runs_on = setting

    request = BuildRequest(TreeChoice(BuildType.release, runs_on=asked))
    assert build(recorded.tools, request) == 0

    argv = _configures(recorded)[0].argv
    assert argv[argv.index("-B") + 1] == str(root / "build" / tree)
    assert f"-DSA_ANY_MACHINE={state}" in argv
    assert ("sushiblas" in cfg.asked[0]["options"]) == (state == "ON")


@pytest.mark.small
def test_a_thread_tree_builds_every_package_with_thread_sanitizer():
    """A TSan tree hands each library the spelling its CLI takes, so every package is instrumented."""
    assert library_packages.package_options(TreeChoice(sanitizer=Sanitizer.thread)) == {
        "sushilog": ("--sanitize", "thread"), "sushiprofiler": ("--sanitize", "thread"),
        "sushiblas": ("--sanitize", "thread"), "sushiruntime": ("--type", "tsan")}
    assert library_packages.package_options(
        TreeChoice(sanitizer=Sanitizer.address_undefined)) == {}


@pytest.mark.small
@pytest.mark.parametrize(("key", "expected"), [
    ("build_type", "release"),
    ("compiler", "clang++"),
    ("options", {"sushiruntime": ("--distributed",),
                 "sushiblas": ("--distributed", "-D", "SB_SYCL_TARGETS=spir64")}),
])
def test_resolve_asks_for_the_closure_with_its_inputs(key, expected):
    """resolve passes the package type, the compiler and the per-package options on."""
    cfg, recorded = _recorded()

    library_packages.resolve(recorded.console, cfg, Path("."), TreeChoice(distributed=True),
                             "spir64")

    assert cfg.asked[0][key] == expected


@pytest.mark.medium
@pytest.mark.parametrize(("platform", "variable"),
                         [("linux", "LD_LIBRARY_PATH"), ("windows", "PATH")])
def test_the_run_dirs_are_written_read_and_put_first_on_the_path(platform, variable, tmp_path):
    """The dirs a tree recorded come back and lead the search path of the platform."""
    env = {variable: "/old"}

    library_packages.record_run_dirs(tmp_path / "build", K_RUN_DIRS)
    library_packages.prepend_run_dirs(Config(platform=platform), env,
                                      library_packages.read_run_dirs(tmp_path / "build"))

    assert env[variable].split(os.pathsep) == [*K_RUN_DIRS, "/old"]


@pytest.mark.medium
def test_a_tree_that_recorded_nothing_has_no_run_dirs(tmp_path):
    assert library_packages.read_run_dirs(tmp_path) == []


@pytest.mark.medium
def test_the_configure_passes_each_package_and_no_checkout_directory(parts):
    root, cfg, recorded = parts

    assert build(recorded.tools, K_RELEASE) == 0

    arguments = _configures(recorded)[0].argv
    assert f"-DSushiRuntime_DIR={K_RUNTIME_CONFIG}" in arguments
    assert f"-DSushiBLAS_DIR={K_BLAS_CONFIG}" in arguments
    assert not [item for item in arguments
                if item.startswith(("-DSUSHIRUNTIME_DIR", "-DSUSHIBLAS_DIR", "-DSUSHILOG_DIR"))]


@pytest.mark.medium
def test_a_build_with_another_toolchain_has_its_tree_and_names_it_to_cmake(project_root):
    """The settings choose both, so every command of the checkout meets in that tree."""
    cfg = offline_config(packages=OfflinePackages(K_DEFINITIONS, K_RUN_DIRS), toolchain="sushisycl")
    recorded = recorded_tools(cfg, K_ENVIRONMENT)

    assert build(recorded.tools, BuildRequest()) == 0

    arguments = _configures(recorded)[0].argv
    assert arguments[arguments.index("-B") + 1] == str(project_root / "build" / "sushisycl-debug")
    assert "-DSUSHI_SYCL_TOOLCHAIN=sushisycl" in arguments


@pytest.mark.medium
def test_a_tree_of_another_toolchain_is_refused(parts):
    """Every object under it would change."""
    root, cfg, recorded = parts
    (_configured_tree(root) / "CMakeCache.txt").write_text("SUSHI_SYCL_TOOLCHAIN:STRING=oneapi\n")

    with pytest.raises(ConfigError, match="oneapi"):
        build(recorded.tools, K_RELEASE)

    assert cfg.asked == []


@pytest.mark.medium
def test_a_distributed_build_builds_the_packages_distributed(parts):
    root, cfg, recorded = parts

    assert build(
        recorded.tools, BuildRequest(TreeChoice(BuildType.release, distributed=True))) == 0

    assert set(cfg.asked[0]["options"]) == {"sushiruntime", "sushiblas"}


@pytest.mark.medium
def test_a_default_tree_cached_as_distributed_is_refused(parts):
    root, cfg, recorded = parts
    _configured_tree(root)
    (_tree(root) / "CMakeCache.txt").write_text("SA_ENABLE_DISTRIBUTED:BOOL=ON\n")

    with pytest.raises(ConfigError, match="sa clean --type release --toolchain intel-llvm --yes"):
        build(recorded.tools, K_RELEASE)

    assert cfg.asked == []


@pytest.mark.medium
def test_the_run_dirs_lead_the_build_environment_and_a_later_run(parts):
    root, cfg, recorded = parts

    assert build(recorded.tools, K_RELEASE) == 0

    configure_env = _configures(recorded)[0].env
    assert configure_env["LD_LIBRARY_PATH"].split(os.pathsep) == [*K_RUN_DIRS, "/old"]
    assert library_packages.read_run_dirs(_tree(root)) == K_RUN_DIRS
    run_env = run_environment(recorded.tools, cfg, _tree(root))
    assert run_env["LD_LIBRARY_PATH"].split(os.pathsep) == [*K_RUN_DIRS, "/old"]


@pytest.mark.medium
def test_a_refused_closure_is_one_error_to_the_build(parts):
    """A build whose closure is refused returns 1 and prints the refusal once."""
    root, cfg, recorded = parts
    cfg.refuse = True

    assert build(recorded.tools, K_RELEASE) == 1

    assert recorded.errors() == ["sushiblas has no checkout"]


@pytest.mark.medium
def test_a_program_runs_under_the_recorded_run_dirs(parts):
    root, cfg, recorded = parts
    library_packages.record_run_dirs(_tree(root, BuildType.debug), K_RUN_DIRS)
    write_executable(_tree(root, BuildType.debug) / "sushiai_train")

    assert run_app(recorded.tools, "sushiai_train", "Train", []) == 0

    program = recorded.runner.commands[-1]
    assert program.env["LD_LIBRARY_PATH"].split(os.pathsep) == [*K_RUN_DIRS, "/old"]


@pytest.mark.small
def test_the_consumer_runs_without_the_package_folders_on_its_path():
    """The consumer's PATH loses the package folders and keeps the other entries."""
    cfg = offline_config("windows", vcpkg_triplet="x")
    env = {"PATH": os.pathsep.join(["pkg/bin", "other"])}

    stripped = consumer_environment(cfg, Path("."), env, ["pkg/bin"])

    assert stripped["PATH"] == "other"


@pytest.mark.medium
def test_sycl_targets_go_to_the_blas_package_alone(parts):
    root, cfg, recorded = parts

    targets = "spir64;nvidia_gpu_sm_86"
    assert build(recorded.tools, replace(K_RELEASE, sycl_targets=targets)) == 0

    assert cfg.asked[0]["options"] == {
        "sushiblas": ("-D", "SB_SYCL_TARGETS=spir64;nvidia_gpu_sm_86")}
    assert not [item for item in _configures(recorded)[0].argv if "SB_SYCL_TARGETS" in item]


@pytest.mark.medium
def test_a_build_that_leaves_the_targets_out_keeps_what_the_tree_has(parts):
    root, cfg, recorded = parts
    _configured_tree(root)
    (_tree(root) / ".sushiai_sycl_targets").write_text("spir64")

    assert build(recorded.tools, K_RELEASE) == 0

    assert cfg.asked[0]["options"] == {"sushiblas": ("-D", "SB_SYCL_TARGETS=spir64")}


@pytest.mark.medium
def test_an_empty_target_list_clears_the_targets_of_the_package(parts):
    """--sycl-targets "" drops the targets the tree recorded."""
    root, cfg, recorded = parts
    _configured_tree(root)
    (_tree(root) / ".sushiai_sycl_targets").write_text("spir64")

    assert build(recorded.tools, replace(K_RELEASE, sycl_targets="")) == 0

    assert cfg.asked[0]["options"] == {}


@pytest.mark.medium
def test_the_package_suite_resolves_again_and_hands_the_consumer_the_packages(project_root):
    cfg, recorded = _recorded(runner_type=_ConsumerBuildingRunner)
    choice = TreeChoice(distributed=True)
    choice.directory(project_root).mkdir(parents=True)

    assert check_package(recorded.tools, cfg, project_root, choice, {}) == 0

    assert cfg.asked[0]["build_type"] == "release"
    assert set(cfg.asked[0]["options"]) == {"sushiruntime", "sushiblas"}
    consumer = _configures(recorded)[0].argv
    assert f"-DSushiRuntime_DIR={K_RUNTIME_CONFIG}" in consumer
    assert f"-DSushiBLAS_DIR={K_BLAS_CONFIG}" in consumer


def _build_release(cfg: Config, recorded: Recorded, root: Path) -> int:
    """Runs a release build of the checkout *root*."""
    return build(recorded.tools, K_RELEASE)


def _test_package_suite(cfg: Config, recorded: Recorded, root: Path) -> int:
    """Runs the package suite of the checkout *root*."""
    TreeChoice().directory(root).mkdir(parents=True)
    return check_package(recorded.tools, cfg, root, TreeChoice(), {})


@pytest.mark.medium
@pytest.mark.parametrize("command", [_build_release, _test_package_suite],
                         ids=["build", "package-suite"])
def test_a_refused_closure_stops_before_any_configure(command, project_root):
    """A refused closure ends the build and the package suite with 1 before a configure runs."""
    cfg, recorded = _recorded(refuse=True)

    assert command(cfg, recorded, project_root) == 1

    assert _configures(recorded) == []


@pytest.mark.medium
def test_the_consumer_gets_the_package_libraries_beside_its_executable(tmp_path):
    prefix, dest, package = tmp_path / "prefix", tmp_path / "dest", tmp_path / "pkg" / "bin"
    (prefix / "bin").mkdir(parents=True)
    dest.mkdir()
    package.mkdir(parents=True)
    (package / "sushiruntime.dll").write_text("", encoding="utf-8")
    recorded = recorded_tools()

    assert deploy_libraries(recorded.console, offline_config("windows"), tmp_path,
                            prefix, dest, [str(package)]) is True

    assert (dest / "sushiruntime.dll").is_file()


@pytest.mark.medium
def test_a_plain_build_configures_the_debug_tree(parts):
    root, cfg, recorded = parts

    assert build(recorded.tools, BuildRequest()) == 0

    arguments = _configures(recorded)[0].argv
    assert arguments[arguments.index("-B") + 1] == str(_tree(root, BuildType.debug))
    assert "-DCMAKE_BUILD_TYPE=Debug" in _configures(recorded)[0].argv


@pytest.mark.medium
@pytest.mark.parametrize(("cache", "defines"), [
    ("CMAKE_BUILD_TYPE:STRING=Release\n", []),
    ("CMAKE_BUILD_TYPE:STRING=Debug\n", ["CMAKE_BUILD_TYPE=Release"]),
], ids=["tree-of-another-type", "define-that-sets-the-type"])
def test_a_debug_build_is_refused_when_another_build_type_is_asked_for(cache, defines, parts):
    """A debug build into a tree of another type, or with a -D that sets the type, is refused."""
    root, cfg, recorded = parts
    _tree(root, BuildType.debug).mkdir(parents=True)
    (_tree(root, BuildType.debug) / "CMakeCache.txt").write_text(cache)

    with pytest.raises(ConfigError):
        build(recorded.tools, BuildRequest(defines=defines))

    assert _configures(recorded) == []


@pytest.mark.medium
def test_a_stopped_gate_refuses_the_build_before_any_configure(parts):
    root, cfg, recorded = parts
    stop = build_admission.stop_file(_tree(root, BuildType.debug))
    stop.parent.mkdir(parents=True)
    stop.write_text("")

    with pytest.raises(BuildStoppedError):
        build(recorded.tools, BuildRequest())

    assert _configures(recorded) == []


@pytest.mark.medium
def test_the_configure_carries_both_launcher_entries(parts):
    root, cfg, recorded = parts

    assert build(recorded.tools, BuildRequest()) == 0

    arguments = _configures(recorded)[0].argv
    assert [item for item in arguments if item.startswith("-DCMAKE_CXX_COMPILER_LAUNCHER=")]
    assert [item for item in arguments if item.startswith("-DCMAKE_CXX_LINKER_LAUNCHER=")]


@pytest.mark.medium
def test_the_compile_takes_the_jobs_the_environment_states_when_no_jobs_are_given(
        parts, monkeypatch):
    """With no --jobs the compile takes CMAKE_BUILD_PARALLEL_LEVEL."""
    root, cfg, recorded = parts
    monkeypatch.setenv("CMAKE_BUILD_PARALLEL_LEVEL", "6")

    assert build(recorded.tools, BuildRequest()) == 0

    assert _jobs_of(_compiles(recorded)[0]) == 6


@pytest.mark.medium
def test_the_compile_takes_the_jobs_the_user_gave(parts):
    root, cfg, recorded = parts

    assert build(recorded.tools, BuildRequest(jobs=3)) == 0

    assert _jobs_of(_compiles(recorded)[0]) == 3


@pytest.mark.medium
def test_the_compile_takes_the_build_jobs_key_when_no_jobs_are_given(parts):
    """Check that the key the --jobs help names is read."""
    root, cfg, recorded = parts
    cfg.build_jobs = 5

    assert build(recorded.tools, BuildRequest()) == 0

    assert _jobs_of(_compiles(recorded)[0]) == 5


@pytest.mark.medium
def test_a_sanitizer_build_configures_its_own_tree(parts):
    root, cfg, recorded = parts

    choice = TreeChoice(sanitizer=Sanitizer.address_undefined)
    assert build(recorded.tools, BuildRequest(choice)) == 0

    arguments = _configures(recorded)[0].argv
    assert arguments[arguments.index("-B") + 1] == str(root / "build" / "asan-debug")
    assert "-DSA_SANITIZE=address,undefined" in arguments
