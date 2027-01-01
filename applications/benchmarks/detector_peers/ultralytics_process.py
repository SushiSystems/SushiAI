# ultralytics_process.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Times one Ultralytics model in a process of its own and prints one JSON line.

Runs with the Python of an environment that holds `torch` and `ultralytics`, never with SushiAI's.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy
import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.cfg import get_cfg

K_GREY = 114
K_VARIANTS = ("fp32", "fp16", "fp16_nhwc", "torchscript")


def read_image(path: Path, size: int) -> tuple[numpy.ndarray, tuple[float, float, float, float]]:
    """Returns an image fitted into a grey square, CHW in 0 to 1, and its scales and offsets.

    The array is contiguous in CHW: torch takes strides over, and NHWC strides would move the model
    off the fast convolutions of cuDNN.
    """
    pixels = cv2.imread(str(path))
    height, width = pixels.shape[:2]
    ratio = min(size / height, size / width)
    fitted_width, fitted_height = round(width * ratio), round(height * ratio)
    left, top = (size - fitted_width) // 2, (size - fitted_height) // 2
    square = numpy.full((size, size, 3), K_GREY, numpy.uint8)
    square[top : top + fitted_height, left : left + fitted_width] = cv2.resize(
        pixels, (fitted_width, fitted_height), interpolation=cv2.INTER_LINEAR
    )
    values = square[:, :, ::-1].transpose(2, 0, 1).astype(numpy.float32) / 255.0
    fit = (fitted_width / size, fitted_height / size, left / size, top / size)
    return numpy.ascontiguousarray(values), fit


def read_boxes(image: Path, fit: tuple[float, float, float, float]) -> numpy.ndarray:
    """Returns the `class cx cy w h` rows of an image in the units of the fitted square."""
    label = image.parent.parent.parent / "labels" / image.parent.name / f"{image.stem}.txt"
    if not label.is_file() or not label.read_text(encoding="utf-8").strip():
        return numpy.zeros((0, 5), numpy.float32)
    rows = numpy.loadtxt(label, dtype=numpy.float32, ndmin=2)
    rows[:, [1, 3]] *= fit[0]
    rows[:, [2, 4]] *= fit[1]
    rows[:, 1] += fit[2]
    rows[:, 2] += fit[3]
    return rows


def read_batches(images: list[Path], batch: int, size: int) -> list[dict[str, torch.Tensor]]:
    """Returns the whole batches of the images in host memory, in the order of the files."""
    batches = []
    for start in range(0, len(images) - batch + 1, batch):
        pixels, rows, owners = [], [], []
        for index, path in enumerate(images[start : start + batch]):
            values, fit = read_image(path, size)
            boxes = read_boxes(path, fit)
            pixels.append(values)
            rows.append(boxes)
            owners.append(numpy.full(len(boxes), index, numpy.float32))
        joined = torch.from_numpy(numpy.concatenate(rows))
        batches.append(
            {
                "img": torch.from_numpy(numpy.stack(pixels)),
                "cls": joined[:, :1],
                "bboxes": joined[:, 1:],
                "batch_idx": torch.from_numpy(numpy.concatenate(owners)),
            }
        )
    return batches


def make_forward(
    model: torch.nn.Module, variant: str, batch: int, size: int
) -> Callable[[dict], tuple[float, float]]:
    """Returns a call that takes a host batch through the model and back to host memory.

    The call returns an output value and the time at which the device was done."""
    model = model.fuse().eval().cuda()
    dtype = torch.float32
    if variant.startswith("fp16"):
        model, dtype = model.half(), torch.float16
    layout = torch.channels_last if variant == "fp16_nhwc" else torch.contiguous_format
    model = model.to(memory_format=layout)
    if variant == "torchscript":
        model.model[-1].export = True
        model.model[-1].format = "torchscript"
        example = torch.zeros(batch, 3, size, size, device="cuda")
        with torch.inference_mode():
            model(example)
        model = torch.jit.freeze(torch.jit.trace(model, example, strict=False))

    def run(rows: dict[str, torch.Tensor]) -> tuple[float, float]:
        with torch.inference_mode():
            result = model(rows["img"].cuda().to(dtype, memory_format=layout))
            heads = result[0] if isinstance(result, (tuple, list)) else result
            torch.cuda.synchronize()
            done = time.perf_counter()
            return float(heads.cpu().flatten()[0]), done

    return run


def make_step(model: torch.nn.Module, variant: str) -> Callable[[dict], tuple[float, float]]:
    """Returns a call that trains on one host batch and returns its loss and its end."""
    model = model.cuda().train()
    model.args = get_cfg()
    for parameter in model.parameters():
        if parameter.is_floating_point():
            parameter.requires_grad_(True)
    decayed = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    optimizer = torch.optim.SGD(
        [{"params": decayed, "weight_decay": 5e-4}, {"params": plain, "weight_decay": 0.0}],
        lr=1e-6,
        momentum=0.937,
        nesterov=True,
    )
    is_mixed = variant.startswith("fp16")
    layout = torch.channels_last if variant == "fp16_nhwc" else torch.contiguous_format
    model = model.to(memory_format=layout)
    scaler = torch.amp.GradScaler("cuda", enabled=is_mixed)

    def run(batch: dict[str, torch.Tensor]) -> tuple[float, float]:
        on_device = {name: value.cuda() for name, value in batch.items()}
        on_device["img"] = on_device["img"].contiguous(memory_format=layout)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=is_mixed):
            loss, _ = model(on_device)
            total = loss.sum()
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        return float(total.detach()), time.perf_counter()

    return run


def main() -> int:
    """Times the samples and prints them with the values that show the work was done."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", choices=("inference", "training"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("images", type=Path, help="a file that lists one image per line")
    parser.add_argument("--variant", choices=K_VARIANTS, default="fp32")
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--samples", type=int, required=True)
    arguments = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    lines = arguments.images.read_text(encoding="utf-8").split("\n")
    images = [Path(line) for line in lines if line]
    batches = read_batches(images, arguments.batch, arguments.size)
    model = YOLO(arguments.weights).model
    if arguments.work == "inference":
        run = make_forward(model, arguments.variant, arguments.batch, arguments.size)
    else:
        run = make_step(model, arguments.variant)

    samples, device, values = [], [], []
    for index in range(arguments.warmup + arguments.samples):
        batch = batches[index % len(batches)]
        begin = time.perf_counter()
        value, done = run(batch)
        elapsed = (time.perf_counter() - begin) * 1e3
        values.append(value)
        if index >= arguments.warmup:
            samples.append(elapsed)
            device.append((done - begin) * 1e3)

    report = {
        "samples_ms": samples,
        "device_ms": device if arguments.work == "inference" else [],
        "values": values,
        "versions": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "cudnn": torch.backends.cudnn.version(),
        },
    }
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
