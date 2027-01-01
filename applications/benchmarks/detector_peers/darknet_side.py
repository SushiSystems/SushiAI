# darknet_side.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs Darknet's own commands and reads the times it prints."""

from __future__ import annotations

import math
import re
from pathlib import Path

from measurement import K_SAMPLES, K_WARMUP, Measurement, PeerRunError, Workspace, run_program
from peer_cases import Case

K_PROGRAMS = {"fp32": "darknet_fp32.exe", "fp16": "darknet_half.exe"}


def _write_data_file(images: Path, workspace: Workspace) -> Path:
    """Writes the `.data` file Darknet reads for a list of images."""
    backup = workspace.scratch / "backup"
    backup.mkdir(exist_ok=True)
    lines = (
        "classes=80",
        f"train={images.as_posix()}",
        f"valid={images.as_posix()}",
        f"names={(workspace.models / 'darknet' / 'coco.names').as_posix()}",
        f"backup={backup.as_posix()}",
    )
    path = workspace.scratch / "peer.data"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_training_cfg(case: Case, workspace: Workspace) -> Path:
    """Writes the model's cfg with the batch, the input and the step count of the case."""
    text = (workspace.models / "darknet" / f"{case.model}.cfg").read_text(encoding="utf-8")
    settings = {
        "batch": case.batch,
        "subdivisions": 1,
        "width": case.size,
        "height": case.size,
        "max_batches": K_WARMUP + K_SAMPLES,
        "learning_rate": 1e-6,
        "mosaic": 0,
    }
    for key, value in settings.items():
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key}={value}", text, count=1)
    text = re.sub(r"(?m)^random\s*=.*$", "random=0", text)
    path = workspace.scratch / "peer.cfg"
    path.write_text(text, encoding="utf-8")
    return path


def _library_path(workspace: Workspace) -> str:
    """Returns the folders of the cuDNN and pthread libraries, as PATH lists them."""
    cudnn = workspace.torch_python.parent / "Lib/site-packages/torch/lib"
    return f"{cudnn};{workspace.darknet / 'src/3rdparty/pthreads/bin'}"


def measure_darknet_accuracy(case: Case, workspace: Workspace) -> float:
    """Returns the mAP at IoU 0.5 that `darknet detector map` prints over every image."""
    data = _write_data_file(workspace.scratch / "every_image.txt", workspace)
    source = workspace.models / "darknet" / case.model
    program = str(workspace.darknet / "build_cuda" / K_PROGRAMS["fp32"])
    command = [program, "detector", "map", str(data), f"{source}.cfg", f"{source}.weights"]
    output = run_program(command, workspace.scratch, _library_path(workspace))
    found = re.search(r"\(mAP@0\.50\) = ([0-9.]+)", output)
    if found is None:
        raise PeerRunError("Darknet printed no mean average precision")
    return float(found.group(1))


def measure_darknet(case: Case, variant: str, workspace: Workspace) -> Measurement:
    """Times one process of Darknet on a case."""
    program = str(workspace.darknet / "build_cuda" / K_PROGRAMS[variant])
    weights = str(workspace.models / "darknet" / f"{case.model}.weights")
    images = workspace.image_list(case.batch, case.work)
    data = str(_write_data_file(images, workspace))
    libraries = _library_path(workspace)
    if case.work == "inference":
        cfg = str(workspace.models / "darknet" / f"{case.model}.cfg")
        lines = images.read_text(encoding="utf-8").splitlines()[: K_WARMUP + K_SAMPLES]
        command = [program, "detector", "test", data, cfg, weights, "-dont_show"]
        output = run_program(command, workspace.scratch, libraries, "\n".join(lines) + "\n")
        times = [float(text) for text in re.findall(r"Predicted in ([0-9.]+) milli", output)]
        check = str(len(re.findall(r"(?m)^[a-z ]+: [0-9]+%", output))) + " boxes"
    else:
        cfg = str(_write_training_cfg(case, workspace))
        command = [program, "detector", "train", data, cfg, weights, "-dont_show", "-clear"]
        output = run_program(command, workspace.scratch, libraries)
        rows = re.findall(r"\d+: ([^,\s]+), \S+ avg loss, \S+ rate, ([0-9.]+) seconds", output)
        times = [float(seconds) * 1e3 for _, seconds in rows]
        check = rows[-1][0] if rows else "nan"
        if not math.isfinite(float(check)):
            raise PeerRunError(f"Darknet printed the loss {check}: {output[-600:]}")
    samples = tuple(times[K_WARMUP : K_WARMUP + K_SAMPLES])
    if len(samples) != K_SAMPLES:
        raise PeerRunError(f"Darknet printed {len(times)} times: {output[-600:]}")
    return Measurement(samples, check)
