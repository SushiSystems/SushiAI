# sushiai_side.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Runs SushiAI through `sa run` and reads the samples from the profiler's record."""

from __future__ import annotations

import json
import re
from pathlib import Path

from measurement import K_SAMPLES, K_WARMUP, Measurement, PeerRunError, Workspace, run_program
from peer_cases import Case

K_CLASSES = 80
K_MAP_PATTERN = r"Mean average precision[^:]*:\s*([0-9.]+)"
K_RECORD = "run.sprec.json"
K_FORWARD = "device.run"
K_FREE_OBJECTIVE = {
    "type": "anchor_free",
    "box_gain": 7.5,
    "class_gain": 0.5,
    "distribution_gain": 1.5,
    "l1_gain": 0.0,
}


def _data_of(case: Case, workspace: Workspace) -> dict:
    """Returns the data section; Darknet stretches an image and Ultralytics letterboxes it."""
    return {
        "reader": "yolo_txt",
        "task": "detection",
        "root": workspace.scratch.as_posix(),
        "split": workspace.image_list(case.batch, case.work).stem,
        "batch_size": case.batch,
        "input": [case.size, case.size],
        "max_objects": 128,
        "classes": K_CLASSES,
        "fit": "resize" if case.peer == "darknet" else "letterbox",
    }


def _training_of(case: Case, variant: str, workspace: Workspace) -> dict:
    """Returns the training file of a case."""
    folder = workspace.scratch / case.model
    imported = json.loads((folder / "train.json").read_text(encoding="utf-8"))
    training = {
        "sushiai_train": 9,
        "model": (folder / "model.json").as_posix(),
        "weights": (folder / "weights.sushi").as_posix(),
        "checkpoint": (workspace.scratch / "trained.sushi").as_posix(),
        "data": _data_of(case, workspace),
        "objective": imported.get("objective", K_FREE_OBJECTIVE),
        "optimizer": {
            "type": "sgd",
            "learning_rate": 1e-6,
            "momentum": 0.937,
            "weight_decay": 5e-4,
            "nesterov": True,
        },
        "epochs": 1,
        "precision": variant,
    }
    return training


def _spans_by_period(record: dict) -> list[list[tuple[str, str, int, int]]]:
    """Returns the (group, name, begin, end) of the spans that end in each period.

    The record files a span under the period it begins in, and a read can begin 2 ns before its own.
    """
    sites = [(site["group"], site["name"]) for site in record["sites"]]
    spans = [
        (*sites[site], begin, end)
        for period in record["periods"]
        for site, begin, end in zip(
            period["runs"]["site"], period["runs"]["begin_ns"], period["runs"]["end_ns"], strict=True
        )
    ]
    return [
        [span for span in spans if period["begin_ns"] < span[3] <= period["end_ns"]]
        for period in record["periods"]
    ]


def _read_samples(record: dict, work: str) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Returns the milliseconds of each period without the read of the images, and the device part.

    An inference sample ends where the decoder begins, when the decoded boxes are in host
    memory, and its device part ends with the forward pass and the decode on the device. A
    training sample is the rest of its period.
    """
    samples, device = [], []
    for period, spans in zip(record["periods"], _spans_by_period(record), strict=True):
        if period["warmup"]:
            continue
        reads = [(begin, end) for group, _, begin, end in spans if group == "data"]
        if not reads:
            raise PeerRunError("a period of the record holds no read of its batch")
        if work == "inference":
            decodes = [begin for group, _, begin, _ in spans if group == "eval"]
            ends = [end for _, name, _, end in spans if name == K_FORWARD]
            device.append((max(ends) - reads[0][1]) / 1e6)
            samples.append((min(decodes) - reads[0][1]) / 1e6)
        else:
            length = period["end_ns"] - period["begin_ns"]
            samples.append((length - sum(end - begin for begin, end in reads)) / 1e6)
    return tuple(samples), tuple(device)


def measure_sushiai_accuracy(case: Case, variant: str, workspace: Workspace) -> float:
    """Returns the mAP at IoU 0.5 that SushiAI prints over every image at a precision."""
    data = _data_of(case, workspace) | {"split": "every_image", "batch_size": 16}
    path = workspace.scratch / "run.json"
    path.write_text(json.dumps({"sushiai_data": 1, "data": data}), encoding="utf-8")
    model = workspace.scratch / case.model
    command = ["sa", "run", "sushiai_inference", "--type", "release", "--"]
    command += [str(model / "model.json"), str(model / "weights.sushi"), str(path)]
    command += ["--precision", variant]
    found = re.search(K_MAP_PATTERN, run_program(command, workspace.repository))
    if found is None:
        raise PeerRunError("SushiAI printed no mean average precision")
    return float(found.group(1))


def measure_sushiai(case: Case, variant: str, workspace: Workspace) -> Measurement:
    """Times one process of SushiAI on a case."""
    scratch = workspace.scratch
    timeline = "inference.batch" if case.work == "inference" else "train.step"
    profile = {
        "sushiprofiler": 1,
        "timeline": timeline,
        "window": {"skip": 0, "wait": 0, "warmup": K_WARMUP, "active": K_SAMPLES, "repeat": 1},
        "sources": {},
        "analyses": [],
        "writers": {"record": {"path": K_RECORD}},
        "output": scratch.as_posix(),
    }
    (scratch / "profile.json").write_text(json.dumps(profile), encoding="utf-8")
    model = scratch / case.model
    if case.work == "inference":
        run_file = {"sushiai_data": 1, "data": _data_of(case, workspace)}
        program = ["sushiai_inference", "--type", "release", "--"]
        program += [str(model / "model.json"), str(model / "weights.sushi")]
        program += ["--precision", variant]
        pattern = K_MAP_PATTERN
    else:
        run_file = _training_of(case, variant, workspace)
        program = ["sushiai_train", "--type", "release", "--"]
        pattern = r"epoch\s+1/1\s+loss\s+(\S+)"
    path = scratch / "run.json"
    path.write_text(json.dumps(run_file), encoding="utf-8")
    record = Path(scratch / K_RECORD)
    record.unlink(missing_ok=True)
    command = ["sa", "run", *program, str(path), "--profile", str(scratch / "profile.json")]
    output = run_program(command, workspace.repository)
    found = re.search(pattern, output)
    if found is None or not record.is_file():
        raise PeerRunError(f"SushiAI printed no result: {output[-600:]}")
    samples, device = _read_samples(json.loads(record.read_text(encoding="utf-8")), case.work)
    return Measurement(samples, found.group(1), device)
