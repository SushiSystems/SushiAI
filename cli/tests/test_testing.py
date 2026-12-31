# test_testing.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests how `sa test` reaches ctest and the shared test command."""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import pytest
from sushicore.cmake_driver import CMakeDriver
from sushicore.console_memory import RecordingConsole
from sushicore.proc_memory import RecordingRunner
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN

from sushiai.services import testing
from sushiai.services.build_trees import TreeChoice
from sushiai.services.sanitizer import Sanitizer
from sushiai.services.suite import Suite

from recorded_tools import Recorded, recorded_tools, write_executable


@pytest.fixture
def recorded() -> Recorded:
    """Returns a toolbox that records its console and its commands."""
    return recorded_tools()


@pytest.fixture
def tree(project_root: Path) -> Path:
    """Returns a project root that holds the default build tree and a file beside it."""
    (project_root / "build" / f"{K_DEFAULT_TOOLCHAIN}-debug").mkdir(parents=True)
    (project_root / "build" / "CMakeCache.txt").write_text("", encoding="utf-8")
    return project_root


def _ctest(recorded: Recorded) -> list[str]:
    """Returns the words of the one ctest command that was run."""
    ran = recorded.commands_with("--output-on-failure")
    assert len(ran) == 1, recorded.runner.commands
    return list(ran[0].argv)


def _value_of(words: list[str], option: str) -> str | None:
    """Returns the word after *option*, or None when *option* is absent."""
    return words[words.index(option) + 1] if option in words else None


@pytest.mark.medium
@pytest.mark.parametrize("jobs", [3, None])
def test_jobs_reach_ctest_as_given(jobs, recorded, tree):
    """--jobs reaches ctest unchanged; None lets sushicore choose one job per core, within free memory."""
    assert testing.test(recorded.tools, jobs=jobs, memory_limit_gb=0.0) == 0
    given = int(_value_of(_ctest(recorded), "--parallel"))
    assert given == jobs if jobs is not None else 1 <= given <= (os.cpu_count() or 1)


@pytest.mark.medium
def test_the_build_jobs_key_is_the_most_a_test_run_takes(recorded, tree):
    """The key bounds a run given no --jobs; free memory may lower it further."""
    settings = dataclasses.replace(recorded.tools.load_config(), build_jobs=5)
    assert testing.test(dataclasses.replace(recorded.tools, load_config=lambda: settings),
                        memory_limit_gb=0.0) == 0
    assert any("default 5" in text for text in recorded.console.texts("info"))


@pytest.mark.medium
@pytest.mark.parametrize(("suite", "include", "exclude"), [
    (Suite.gating, "^(small|medium)$", "^quarantined$"),
    (Suite.large, "^(large)$", "^quarantined$"),
    (Suite.all, "^(small|medium|large)$", None),
])
def test_a_suite_reaches_ctest_as_the_labels_of_the_shared_command(suite, include, exclude,
                                                                    recorded, tree):
    """Each suite name becomes the shared label patterns, and every run asks ctest for a JUnit file."""
    assert testing.test(recorded.tools, suite, memory_limit_gb=0.0) == 0
    words = _ctest(recorded)
    assert (_value_of(words, "-L"), _value_of(words, "-LE")) == (include, exclude)
    assert Path(_value_of(words, "--output-junit")).name == "junit.xml"


@pytest.mark.medium
@pytest.mark.parametrize(("sanitizer", "tree_name", "judged"), [
    (None, f"{K_DEFAULT_TOOLCHAIN}-debug", True),
    (Sanitizer.address_undefined, f"{K_DEFAULT_TOOLCHAIN}-debug-asan", False),
    (Sanitizer.thread, f"{K_DEFAULT_TOOLCHAIN}-debug-tsan", False),
])
def test_only_an_unsanitized_tree_is_judged_by_the_time_limits(sanitizer, tree_name, judged,
                                                               recorded, project_root,
                                                               monkeypatch):
    """A sanitizer slows every test several times over, so its tree runs without the time limits."""
    (project_root / "build" / tree_name).mkdir(parents=True)
    asked: dict[str, object] = {}
    monkeypatch.setattr(testing, "run_tests",
                        lambda *args, **options: asked.update(options) or 0)

    assert testing.test(recorded.tools, choice=TreeChoice(sanitizer=sanitizer), memory_limit_gb=0.0) == 0

    assert asked["time_limits"] is judged


class _FailingShardRunner(RecordingRunner):
    """A runner whose ctest leaves the files of a run in which one case of one shard failed."""

    def __init__(self, console, tree: Path, shard: str) -> None:
        """Keep the tree the run writes its results into and the shard that fails."""
        super().__init__(console)
        self._tree = tree
        self._shard = shard

    def run_drained(self, cmd, cwd, env=None) -> int:
        """Records *cmd*; a ctest run writes its JUnit file and the shard's result file and fails."""
        code = super().run_drained(cmd, cwd, env)
        if "--output-junit" not in cmd:
            return code
        junit = Path(cmd[cmd.index("--output-junit") + 1])
        junit.parent.mkdir(parents=True, exist_ok=True)
        junit.write_text(
            f'<testsuite><testcase name="{self._shard}" status="fail"><failure/></testcase></testsuite>',
            encoding="utf-8")
        results = self._tree / "test_results" / "gtest"
        results.mkdir(parents=True, exist_ok=True)
        (results / f"{self._shard}.xml").write_text(
            '<testsuites><testsuite><testcase name="One" classname="Small_A"><failure/></testcase>'
            "</testsuite></testsuites>", encoding="utf-8")
        return 1


@pytest.mark.medium
def test_a_failed_shard_reruns_by_gtest_filter_on_its_program_and_not_by_ctest_over_the_shard(tree):
    """sa hands the shared command a run_program, so only the failing case of a failed shard reruns."""
    build = tree / "build" / f"{K_DEFAULT_TOOLCHAIN}-debug"
    shard = "sushiai_tests.small_shard_0of1"
    program = write_executable(build / "bin" / "sushiai_tests")
    (build / "CTestTestfile.cmake").write_text(
        f'add_test([=[{shard}]=] "{program.as_posix()}")\n', encoding="utf-8")
    console = RecordingConsole()
    runner = _FailingShardRunner(console, build, shard)
    base = recorded_tools()
    tools = dataclasses.replace(base.tools, console=console, runner=runner,
                                driver=CMakeDriver(console, runner))

    assert testing.test(tools, memory_limit_gb=0.0) == 1

    commands = [command.argv for command in runner.commands]
    reruns = [argv for argv in commands if argv[0] == str(program)]
    assert [argv[1] for argv in reruns] == ["--gtest_filter=Small_A.One"]
    assert len([argv for argv in commands if "--output-on-failure" in argv]) == 1
