# ultralytics_side.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Starts `ultralytics_process.py` with the Python that holds torch and reads its report."""

from __future__ import annotations

import json
import re
from pathlib import Path

from measurement import K_SAMPLES, K_WARMUP, Measurement, PeerRunError, Workspace, run_program
from peer_cases import Case

K_PROCESS = Path(__file__).with_name("ultralytics_process.py")


def measure_ultralytics_accuracy(case: Case, workspace: Workspace) -> float:
    """Returns the mAP at IoU 0.5 of Ultralytics' validation over every image."""
    images = (workspace.scratch / "every_image.txt").as_posix()
    data = workspace.scratch / "every_image.yaml"
    names = (workspace.models / "darknet" / "coco.names").read_text(encoding="utf-8").split("\n")
    rows = [f"  {index}: {name}" for index, name in enumerate(names) if name]
    data.write_text("\n".join([f"train: {images}", f"val: {images}", "names:", *rows]) + "\n")
    weights = workspace.models / "ultralytics" / f"{case.model}.pt"
    program = K_PROCESS.with_name("ultralytics_accuracy.py")
    command = [str(workspace.torch_python), str(program), str(weights), str(data), str(case.size)]
    found = re.search(r"map50=([0-9.]+)", run_program(command, workspace.scratch))
    if found is None:
        raise PeerRunError("Ultralytics printed no mean average precision")
    return float(found.group(1))


def measure_ultralytics(case: Case, variant: str, workspace: Workspace) -> Measurement:
    """Times one process of Ultralytics on a case."""
    command = [str(workspace.torch_python), str(K_PROCESS), case.work]
    command.append(str(workspace.models / "ultralytics" / f"{case.model}.pt"))
    command.append(str(workspace.image_list(case.batch, case.work)))
    options = {
        "--variant": variant,
        "--batch": case.batch,
        "--size": case.size,
        "--warmup": K_WARMUP,
        "--samples": K_SAMPLES,
    }
    for name, value in options.items():
        command += [name, str(value)]
    output = run_program(command, workspace.scratch)
    lines = [line for line in output.splitlines() if line.startswith("{")]
    if not lines:
        raise PeerRunError(f"Ultralytics printed no report: {output[-600:]}")
    report = json.loads(lines[-1])
    check = f"{report['values'][-1]:.4f}"
    return Measurement(tuple(report["samples_ms"]), check, tuple(report["device_ms"]))
