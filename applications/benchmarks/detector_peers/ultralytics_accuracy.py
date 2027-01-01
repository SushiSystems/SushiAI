# ultralytics_accuracy.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Prints the mAP at IoU 0.5 that Ultralytics' own validation reports for a model.

Runs with the Python of an environment that holds `ultralytics`.
"""

from __future__ import annotations

import sys
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    """Validates the weights of the first argument on the data file of the second."""
    weights, data, size = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
    # Ultralytics leaves a cache beside the labels it read; the dataset stays as it was.
    image = Path(data.with_suffix(".txt").read_text(encoding="utf-8").split("\n", 1)[0])
    cache = image.parent.parent.parent / "labels" / f"{image.parent.name}.cache"
    had_cache = cache.is_file()
    # A square input, as SushiAI reads; the default would shape each batch to its images.
    result = YOLO(weights).val(
        data=str(data),
        imgsz=size,
        batch=16,
        rect=False,
        workers=0,
        plots=False,
        project=str(data.parent / "validation"),
        exist_ok=True,
    )
    if not had_cache:
        cache.unlink(missing_ok=True)
    print(f"map50={result.box.map50:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
