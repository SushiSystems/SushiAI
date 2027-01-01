# run_peers.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Times SushiAI beside Ultralytics and Darknet, in turn, and writes one CSV row per process.

See README.md in this folder for what is inside the clock and how the sides differ.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

from darknet_side import measure_darknet, measure_darknet_accuracy
from measurement import K_SAMPLES, K_WARMUP, PeerRunError, Workspace, run_program
from peer_cases import K_CASES, Case
from sushiai_side import measure_sushiai, measure_sushiai_accuracy
from ultralytics_side import measure_ultralytics, measure_ultralytics_accuracy

K_REPOSITORY = Path(__file__).resolve().parents[3]
K_SIDES = {
    "sushiai": measure_sushiai,
    "ultralytics": measure_ultralytics,
    "darknet": measure_darknet,
}
K_PEER_ACCURACY = {
    "ultralytics": measure_ultralytics_accuracy,
    "darknet": measure_darknet_accuracy,
}
K_COLUMNS = (
    "format_version",
    "round",
    "case",
    "side",
    "variant",
    "median_ms",
    "lower_quartile_ms",
    "upper_quartile_ms",
    "device_median_ms",
    "samples",
    "check",
    "clock_mhz",
    "error",
)
K_FORMAT_VERSION = 1
K_ACCURACY_VERSION = 2


def write_image_lists(images: Path, scratch: Path) -> None:
    """Writes one list per batch size and work.

    Every training step reads the same images, so the losses of two sides can be compared.
    """
    files = [path.as_posix() for path in sorted(images.glob("*.jpg"))]
    every = "\n".join(files) + "\n"
    (scratch / "every_image.txt").write_text(every, encoding="utf-8", newline="\n")
    steps = K_WARMUP + K_SAMPLES
    for case in K_CASES:
        count = case.batch * steps
        source = files if case.work == "inference" else files[: case.batch]
        rows = (source * (count // len(source) + 1))[:count]
        path = scratch / f"{case.work}_{case.batch}.txt"
        path.write_text("\n".join(rows) + "\n", encoding="utf-8", newline="\n")


def import_models(workspace: Workspace) -> None:
    """Imports the models of the cases that the scratch folder does not hold yet."""
    for case in K_CASES:
        folder = workspace.scratch / case.model
        if (folder / "weights.sushi").is_file():
            continue
        source = workspace.models / case.peer / case.model
        files = [f"{source}.pt"] if case.peer == "ultralytics" else [f"{source}.cfg"]
        if case.peer == "darknet":
            files.append(f"{source}.weights")
        command = ["sa", "run", "sushiai_import", "--type", "release", "--", case.peer, *files]
        run_program([*command, "--output", str(folder)], workspace.repository)


def write_environment(workspace: Workspace, path: Path) -> None:
    """Writes the versions and the device the numbers belong to."""
    versions = (
        "import json, torch, ultralytics; print(json.dumps({'torch': torch.__version__, "
        "'cudnn': torch.backends.cudnn.version(), 'ultralytics': ultralytics.__version__}))"
    )
    peers = run_program([str(workspace.torch_python), "-c", versions], workspace.scratch)
    device = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
    describe = ["git", "rev-parse", "--short", "HEAD"]
    siblings = {
        name: run_program(describe, workspace.repository.parent / name).strip()
        for name in ("sushiai", "sushiblas", "sushiruntime")
    }
    environment = {
        "format_version": K_FORMAT_VERSION,
        "date": datetime.date.today().isoformat(),
        "system": platform.platform(),
        "processor": platform.processor(),
        "device": run_program(device, workspace.scratch).strip(),
        "commits": siblings | {"darknet": run_program(describe, workspace.darknet / "src").strip()},
        "ultralytics": json.loads(peers.splitlines()[-1]),
        "warmup": K_WARMUP,
        "samples": K_SAMPLES,
    }
    path.write_text(json.dumps(environment, indent=4) + "\n", encoding="utf-8", newline="\n")


def read_clock() -> str:
    """Returns the clock of the device right after a run, in MHz."""
    command = ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader,nounits"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=20, check=False)
    return done.stdout.strip()


def run_side(case: Case, side: str, variant: str, workspace: Workspace) -> dict[str, object]:
    """Returns the row of one process; a side that fails gives its reason in place of a time."""
    row: dict[str, object] = {"case": case.name, "side": side, "variant": variant}
    try:
        measured = K_SIDES[side](case, variant, workspace)
    except PeerRunError as error:
        row["error"] = " ".join(str(error).split())[-300:]
        return row
    lower, middle, upper = statistics.quantiles(measured.samples_ms, n=4, method="inclusive")
    row["median_ms"] = f"{middle:.3f}"
    row["lower_quartile_ms"] = f"{lower:.3f}"
    row["upper_quartile_ms"] = f"{upper:.3f}"
    if measured.device_ms:
        row["device_median_ms"] = f"{statistics.median(measured.device_ms):.3f}"
    row["samples"] = len(measured.samples_ms)
    row["check"] = measured.check
    row["clock_mhz"] = read_clock()
    return row


def write_accuracy(workspace: Workspace, only: str, path: Path) -> None:
    """Writes the mAP each side reports for the model of each inference case."""
    cases = {case.model: case for case in K_CASES if case.work == "inference" and only in case.name}
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("format_version", "model", "size", "side", "variant", "map50"))
        for model, case in cases.items():
            values = {
                ("sushiai", variant): measure_sushiai_accuracy(case, variant, workspace)
                for variant in case.sushiai_variants
            }
            values[case.peer, "fp32"] = K_PEER_ACCURACY[case.peer](case, workspace)
            for (side, variant), value in values.items():
                row = (K_ACCURACY_VERSION, model, case.size, side, variant, f"{value:.4f}")
                writer.writerow(row)
                print(model, side, variant, f"{value:.4f}", flush=True)


def main() -> int:
    """Runs every case the asked number of rounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True, help="holds darknet/, ultralytics/")
    parser.add_argument("--images", type=Path, required=True, help="the images of COCO128")
    parser.add_argument("--torch-python", type=Path, required=True)
    parser.add_argument("--darknet", type=Path, required=True, help="holds src/ and build_cuda/")
    parser.add_argument("--scratch", type=Path, default=K_REPOSITORY / "build" / "peers")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--only", default="", help="runs the cases whose name holds this text")
    parser.add_argument("--output", type=Path, required=True, help="the folder of the CSV files")
    arguments = parser.parse_args()

    scratch = arguments.scratch.resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    workspace = Workspace(
        K_REPOSITORY, arguments.models, scratch, arguments.torch_python, arguments.darknet
    )
    write_image_lists(arguments.images, scratch)
    import_models(workspace)

    arguments.output.mkdir(parents=True, exist_ok=True)
    write_environment(workspace, arguments.output / "environment.json")
    write_accuracy(workspace, arguments.only, arguments.output / "accuracy.csv")

    failures = 0
    with (arguments.output / "timings.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, K_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for turn in range(1, arguments.rounds + 1):
            for case in (case for case in K_CASES if arguments.only in case.name):
                sides = [("sushiai", variant) for variant in case.sushiai_variants]
                sides += [(case.peer, variant) for variant in case.peer_variants]
                for side, variant in sides:
                    row = run_side(case, side, variant, workspace)
                    row |= {"format_version": K_FORMAT_VERSION, "round": turn}
                    failures += "error" in row
                    writer.writerow(row)
                    stream.flush()
                    print(turn, *(str(row.get(name, "")) for name in K_COLUMNS[2:]), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
