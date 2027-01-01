# peer_cases.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Lists what is timed: the models, the work, the batch, the input and the sides of each case."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Case:
    """One workload that SushiAI and one peer run."""

    model: str
    peer: str
    work: str
    batch: int
    size: int
    sushiai_variants: tuple[str, ...]
    peer_variants: tuple[str, ...]

    @property
    def name(self) -> str:
        """Names the case as the results file does."""
        return f"{self.work}/{self.model}/b{self.batch}/{self.size}"


K_TORCH_INFERENCE = ("fp32", "torchscript", "fp16", "fp16_nhwc")
K_TORCH_TRAINING = ("fp32", "fp16", "fp16_nhwc")
K_BOTH = ("fp32", "fp16")

K_CASES = (
    *(
        Case(model, "ultralytics", "inference", batch, 640, ("fp32",), K_TORCH_INFERENCE)
        for model in ("yolov8n", "yolo11n", "yolo26n")
        for batch in (1, 16)
    ),
    Case("yolov8n", "ultralytics", "training", 16, 640, K_BOTH, K_TORCH_TRAINING),
    Case("yolo11n", "ultralytics", "training", 16, 640, K_BOTH, K_TORCH_TRAINING),
    Case("yolov3-tiny", "darknet", "inference", 1, 416, ("fp32",), K_BOTH),
    Case("yolov4-tiny", "darknet", "inference", 1, 416, ("fp32",), K_BOTH),
    Case("yolov7-tiny", "darknet", "inference", 1, 416, ("fp32",), K_BOTH),
    Case("yolov4", "darknet", "inference", 1, 608, ("fp32",), K_BOTH),
    Case("yolov4-tiny", "darknet", "training", 16, 416, ("fp32",), ("fp32",)),
    Case("yolov7-tiny", "darknet", "training", 16, 416, ("fp32",), ("fp32",)),
    Case("yolov4", "darknet", "training", 4, 608, ("fp32",), ("fp32",)),
)
