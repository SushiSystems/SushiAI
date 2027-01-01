# measurement.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds what one process of one side reports, and the errors a side raises."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

K_WARMUP = 3
K_SAMPLES = 15
K_TIMEOUT_SECONDS = 300


class PeerRunError(Exception):
    """A side did not run or its output held no timing."""


@dataclass(frozen=True, slots=True)
class Measurement:
    """The timed samples of one process, and a value that shows it did the work.

    `device_ms` holds the part of each sample before the read-back, empty where a side cannot tell.
    """

    samples_ms: tuple[float, ...]
    check: str
    device_ms: tuple[float, ...] = ()


@dataclass(frozen=True, slots=True)
class Workspace:
    """Where the models, the images and the other sides are on this machine."""

    repository: Path
    models: Path
    scratch: Path
    torch_python: Path
    darknet: Path

    def image_list(self, batch: int, work: str) -> Path:
        """Returns the list of images of a case, which `write_image_lists` wrote."""
        return self.scratch / f"{work}_{batch}.txt"


def run_program(command: list[str], folder: Path, path: str | None = None, text: str = "") -> str:
    """Returns what a program printed on both streams.

    Raises:
        PeerRunError: The program failed or ran over its limit.
    """
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    if path is not None:
        environment["PATH"] = path + os.pathsep + environment["PATH"]
    try:
        done = subprocess.run(
            command,
            cwd=folder,
            env=environment,
            input=text,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            timeout=K_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PeerRunError(f"{command[0]}: {error}") from error
    if done.returncode != 0:
        raise PeerRunError(f"{command[0]} exited with {done.returncode}: {done.stdout[-600:]}")
    return done.stdout
