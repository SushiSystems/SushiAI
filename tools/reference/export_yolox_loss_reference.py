# export_yolox_loss_reference.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Exports the loss terms and port gradients of YOLOX 0.3.0 on fixed head outputs.

The head outputs are drawn from a seed, so no checkpoint and no image are read.
Usage: see tools/reference/README.md, "export_yolox_loss_reference.py".
"""

from __future__ import annotations

import argparse
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

try:
    from export_yolo26_reference import (
        K_LAYOUT_AS_IS,
        K_LAYOUT_NHWC,
        K_MANIFEST_NAME,
        ExportError,
        ExportedTensor,
        PinMismatchError,
        ReferenceFile,
        build_manifest,
        encode_files,
        export_tensor,
        to_exported,
    )
except ImportError:  # imported as reference.export_yolox_loss_reference, with tools/ on the path
    from reference.export_yolo26_reference import (
        K_LAYOUT_AS_IS,
        K_LAYOUT_NHWC,
        K_MANIFEST_NAME,
        ExportError,
        ExportedTensor,
        PinMismatchError,
        ReferenceFile,
        build_manifest,
        encode_files,
        export_tensor,
        to_exported,
    )

if TYPE_CHECKING:
    import torch

K_GENERATOR = "tools/reference/export_yolox_loss_reference.py"
K_YOLOX_VERSION = "0.3.0"
K_FIXTURES = "vision/training/fixtures/yolox_loss"
K_REFERENCE_FILE = "loss.sacp"
K_IMAGE_SIDE = 64
K_STRIDES = (8, 16, 32)
K_CLASS_COUNT = 3
K_BOX_GAIN = 5.0
K_DEFAULT_SEED = 0
K_ROLES = ("boxes", "objectness", "classes")
K_L1_CASES = {"with_l1": True, "without_l1": False}
K_OFFSET_RANGE = (-0.5, 1.5)
K_LOG_SIZE_RANGE = (0.0, 2.0)

Truth = Sequence[Sequence[tuple[int, float, float, float, float]]]

K_TRUTH: Truth = (  # per image: (class, centre x, centre y, width, height) in pixels
    ((0, 20.0, 20.0, 24.0, 16.0), (1, 26.0, 24.0, 20.0, 28.0), (2, 44.0, 40.0, 32.0, 36.0)),
    ((1, 32.0, 32.0, 48.0, 40.0),),
    (),
)


@dataclass(frozen=True, slots=True)
class PaddedTruth:
    """Holds the truth of a batch padded to one box count, as SushiAI reads it."""

    corners: list[list[list[float]]]
    classes: list[list[int]]
    valid: list[list[int]]


@dataclass(frozen=True, slots=True)
class LossRun:
    """Holds what one YOLOX loss evaluation and its backward produced."""

    terms: dict[str, Any]
    gradients: list[dict[str, Any]]
    matches: dict[int, tuple[Any, Any, Any]]


def padded_truth(truth: Truth) -> PaddedTruth:
    """Returns the truth as corners, classes and validity, each image padded to the longest."""
    longest = max(len(boxes) for boxes in truth)
    corners, classes, valid = [], [], []
    for boxes in truth:
        padding = longest - len(boxes)
        corners.append(
            [[x - w / 2, y - h / 2, x + w / 2, y + h / 2] for _c, x, y, w, h in boxes]
            + [[0.0, 0.0, 0.0, 0.0] for _ in range(padding)],
        )
        classes.append([box[0] for box in boxes] + [0] * padding)
        valid.append([1] * len(boxes) + [0] * padding)
    return PaddedTruth(corners, classes, valid)


def yolox_labels(truth: Truth) -> list[list[list[float]]]:
    """Returns YOLOX's labels [B, M, 5]: class, centre x, centre y, width, height; zeros pad."""
    longest = max(len(boxes) for boxes in truth)
    return [
        [[float(value) for value in box] for box in boxes]
        + [[0.0] * 5 for _ in range(longest - len(boxes))]
        for boxes in truth
    ]


def draw_ports(seed: int) -> list[dict[str, torch.Tensor]]:
    """Returns the raw head outputs of every level, NCHW, finest first."""
    import torch  # noqa: PLC0415

    generator = torch.Generator().manual_seed(seed)

    def uniform(shape: tuple[int, ...], bounds: tuple[float, float]) -> torch.Tensor:
        low, high = bounds
        return torch.rand(shape, generator=generator) * (high - low) + low

    batch = len(K_TRUTH)
    ports = []
    for stride in K_STRIDES:
        side = K_IMAGE_SIDE // stride
        offsets = uniform((batch, 2, side, side), K_OFFSET_RANGE)
        log_sizes = uniform((batch, 2, side, side), K_LOG_SIZE_RANGE)
        ports.append(
            {
                "boxes": torch.cat([offsets, log_sizes], 1),
                "objectness": torch.randn((batch, 1, side, side), generator=generator),
                "classes": torch.randn((batch, K_CLASS_COUNT, side, side), generator=generator),
            },
        )
    return ports


def run_loss(ports: list[dict[str, torch.Tensor]], use_l1: bool) -> LossRun:
    """Runs YOLOXHead.get_losses on the ports, as its training forward does, and the backward."""
    import torch  # noqa: PLC0415
    from yolox.models.yolo_head import YOLOXHead  # noqa: PLC0415

    head = YOLOXHead(K_CLASS_COUNT, strides=list(K_STRIDES))
    head.use_l1 = use_l1
    matches: dict[int, tuple[Any, Any, Any]] = {}
    assign = head.get_assignments

    def record(batch_index: int, *arguments: Any) -> tuple[Any, ...]:
        result = assign(batch_index, *arguments)
        _classes, foreground, overlaps, matched, _count = result
        matches[batch_index] = (foreground.clone(), matched.clone(), overlaps.clone())
        return result

    head.get_assignments = record
    leaves = [{role: port[role].clone().requires_grad_(True) for role in K_ROLES} for port in ports]
    outputs, x_shifts, y_shifts, strides, raw_boxes = [], [], [], [], []
    for level, (stride, leaf) in enumerate(zip(K_STRIDES, leaves)):
        joined = torch.cat([leaf[role] for role in K_ROLES], 1)
        output, grid = head.get_output_and_grid(joined, level, stride, joined.type())
        outputs.append(output)
        x_shifts.append(grid[:, :, 0])
        y_shifts.append(grid[:, :, 1])
        strides.append(torch.zeros(1, grid.shape[1]).fill_(stride).type_as(joined))
        if use_l1:
            batch, _, height, width = leaf["boxes"].shape
            flat = leaf["boxes"].view(batch, 1, 4, height, width).permute(0, 1, 3, 4, 2)
            raw_boxes.append(flat.reshape(batch, -1, 4).clone())

    labels = torch.tensor(yolox_labels(K_TRUTH), dtype=torch.float32)
    total, weighted_box, objectness, classes, l1, _ratio = head.get_losses(
        None, x_shifts, y_shifts, strides, labels, torch.cat(outputs, 1), raw_boxes,
        dtype=torch.float32,
    )
    total.backward()
    terms = {
        "total": total,
        "box": weighted_box / K_BOX_GAIN,
        "objectness": objectness,
        "classes": classes,
        "l1": torch.as_tensor(l1, dtype=torch.float32),
    }
    gradients = [{role: leaf[role].grad for role in K_ROLES} for leaf in leaves]
    return LossRun(terms, gradients, matches)


def cell_targets(matches: dict[int, tuple[Any, Any, Any]]) -> list[dict[str, torch.Tensor]]:
    """Returns each level's [B, H, W, channels] targets of the matched cells, zeros elsewhere.

    A box target is x1, y1, x2, y2 in cells of its level; a class target is the one-hot class of
    the matched truth times the IoU of the cell's prediction with it.
    """
    import torch  # noqa: PLC0415

    sides = [K_IMAGE_SIDE // stride for stride in K_STRIDES]
    strides = torch.cat(
        [torch.full((side * side,), float(stride)) for side, stride in zip(sides, K_STRIDES)],
    )
    batch = len(K_TRUTH)
    weights = torch.zeros(batch, len(strides), 1)
    boxes = torch.zeros(batch, len(strides), 4)
    classes = torch.zeros(batch, len(strides), K_CLASS_COUNT)
    labels = torch.tensor(yolox_labels(K_TRUTH), dtype=torch.float32)
    for image, (foreground, matched, overlaps) in matches.items():
        cells = foreground.nonzero().flatten()
        truth = labels[image, matched]
        centres, sizes = truth[:, 1:3], truth[:, 3:5]
        weights[image, cells] = 1.0
        boxes[image, cells] = torch.cat(
            [centres - sizes / 2, centres + sizes / 2], 1,
        ) / strides[cells].unsqueeze(1)
        one_hot = torch.nn.functional.one_hot(truth[:, 0].long(), K_CLASS_COUNT).float()
        classes[image, cells] = one_hot * overlaps.unsqueeze(1)

    levels = []
    first = 0
    for side in sides:
        last = first + side * side
        levels.append(
            {
                "box_weights": weights[:, first:last].reshape(batch, side, side, 1),
                "box_targets": boxes[:, first:last].reshape(batch, side, side, 4),
                "class_targets": classes[:, first:last].reshape(batch, side, side, -1),
            },
        )
        first = last
    return levels


def reference_tensors(seed: int) -> list[ExportedTensor]:
    """Returns every tensor of the reference file, computed from the seed."""
    import torch  # noqa: PLC0415

    ports = draw_ports(seed)
    tensors = [
        export_tensor(f"ports.level{level}.{role}", port[role], "drawn from the seed",
                      K_LAYOUT_NHWC)
        for level, port in enumerate(ports)
        for role in K_ROLES
    ]
    truth = padded_truth(K_TRUTH)
    for name, values, dtype in (
        ("boxes", truth.corners, torch.float32),
        ("labels", truth.classes, torch.int64),
        ("valid", truth.valid, torch.int32),
    ):
        tensor = torch.tensor(values, dtype=dtype)
        tensors.append(
            to_exported(f"truth.{name}", tensor, "K_TRUTH", K_LAYOUT_AS_IS, tensor.shape),
        )
    for case, use_l1 in K_L1_CASES.items():
        run = run_loss(ports, use_l1)
        if use_l1:
            for level, targets in enumerate(cell_targets(run.matches)):
                tensors.extend(
                    export_tensor(f"targets.level{level}.{name}", value,
                                  "YOLOXHead.get_assignments")
                    for name, value in targets.items()
                )
        tensors.extend(
            export_tensor(f"{case}.loss.{name}", value, "YOLOXHead.get_losses")
            for name, value in run.terms.items()
        )
        tensors.extend(
            export_tensor(f"{case}.gradient.level{level}.{role}", gradient[role],
                          "torch.autograd, backward of the total", K_LAYOUT_NHWC)
            for level, gradient in enumerate(run.gradients)
            for role in K_ROLES
        )
    return tensors


def run(tests_dir: Path, seed: int) -> list[Path]:
    """Writes the reference file and its manifest below @p tests_dir and returns both paths.

    Raises:
        PinMismatchError: The installed yolox is not the pinned release.
    """
    import torch  # noqa: PLC0415
    import yolox  # noqa: PLC0415

    if yolox.__version__ != K_YOLOX_VERSION:
        raise PinMismatchError(f"yolox {yolox.__version__} is installed; {K_YOLOX_VERSION} is read")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

    tensors = reference_tensors(seed)
    reference = ReferenceFile(K_REFERENCE_FILE, tuple(tensors), {"seed": seed})
    payloads = encode_files([reference])
    facts = {
        "generator": K_GENERATOR,
        "yolox_version": yolox.__version__,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "seed": seed,
    }
    manifest = build_manifest(facts, [reference], payloads, external=False)
    folder = tests_dir / K_FIXTURES
    folder.mkdir(parents=True, exist_ok=True)
    written = [folder / K_REFERENCE_FILE, folder / K_MANIFEST_NAME]
    written[0].write_bytes(payloads[K_REFERENCE_FILE])
    written[1].write_bytes(manifest.encode("utf-8"))
    return written


def parse_arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parses the command line."""
    parser = argparse.ArgumentParser(description="Writes YOLOX 0.3.0's loss and port gradients.")
    parser.add_argument("tests_dir", type=Path, help="the tests/ folder of the repository")
    parser.add_argument("--seed", type=int, default=K_DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the export and returns the exit code: 0 on success, 1 with one line on stderr."""
    arguments = parse_arguments(argv)
    try:
        written = run(arguments.tests_dir, arguments.seed)
    except (ExportError, ImportError, OSError) as error:
        print(f"export_yolox_loss_reference: {error}", file=sys.stderr)
        return 1
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
