# reference_files.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Turns torch tensors into the reference files the tests read, and describes them in a manifest.

The layouts and the manifest keys are in tools/reference/README.md.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from reference.export_error import ReferenceMismatchError
from reference.sacp_file import SacpRecord, encode_sacp

if TYPE_CHECKING:
    import torch

K_MANIFEST_NAME = "MANIFEST.json"
K_MANIFEST_FORMAT_VERSION = 1
K_WRITTEN_DTYPES = {"float32": "float32", "int32": "int32", "int64": "int64", "bool": "int32"}

K_LAYOUT_CONV = "conv_weight"
K_LAYOUT_DEPTHWISE = "depthwise_weight"
K_LAYOUT_VECTOR = "channel_vector"
K_LAYOUT_UNSPECIFIED = "unspecified"
K_LAYOUT_NHWC = "nchw_to_nhwc"
K_LAYOUT_ANCHOR_ROWS = "anchor_rows"
K_LAYOUT_AS_IS = "as_is"


@dataclass(frozen=True, slots=True)
class ExportedTensor:
    """Holds one written tensor and the facts the manifest records about it."""

    record: SacpRecord
    source: str
    layout: str
    original_shape: tuple[int, ...]
    minimum: float
    maximum: float
    mean: float


@dataclass(frozen=True, slots=True)
class ReferenceFile:
    """Holds the tensors of one SACP file and the conditions they were produced under."""

    name: str
    tensors: tuple[ExportedTensor, ...]
    context: dict[str, Any]


def encode_files(files: Sequence[ReferenceFile]) -> dict[str, bytes]:
    """Returns the SACP bytes of each reference file by file name."""
    return {
        reference.name: encode_sacp([tensor.record for tensor in reference.tensors])
        for reference in files
    }


def build_manifest(
    run_facts: dict[str, Any],
    files: Sequence[ReferenceFile],
    payloads: dict[str, bytes],
    external: frozenset[str] = frozenset(),
) -> str:
    """Returns the manifest text for the files, with each file's digest and size.

    Args:
        external: The files written outside the fixture folders.
    """
    entries = []
    for reference in files:
        data = payloads[reference.name]
        entries.append(
            {
                "name": reference.name,
                "location": "external" if reference.name in external else "fixture_folder",
                "sha256": hashlib.sha256(data).hexdigest(),
                "size_bytes": len(data),
                "context": reference.context,
                "tensors": [_describe_tensor(tensor) for tensor in reference.tensors],
            },
        )
    manifest = {"format_version": K_MANIFEST_FORMAT_VERSION, **run_facts, "files": entries}
    return json.dumps(manifest, indent=2, allow_nan=False) + "\n"


def _describe_tensor(tensor: ExportedTensor) -> dict[str, Any]:
    """Returns the manifest entry of one tensor."""
    return {
        "name": tensor.record.name,
        "dtype": tensor.record.dtype,
        "shape": list(tensor.record.shape),
        "original_shape": list(tensor.original_shape),
        "layout": tensor.layout,
        "source": tensor.source,
        "min": tensor.minimum,
        "max": tensor.maximum,
        "mean": tensor.mean,
    }


def to_exported(
    name: str,
    tensor: torch.Tensor,
    source: str,
    layout: str,
    original_shape: Sequence[int],
) -> ExportedTensor:
    """Returns the tensor as little-endian bytes with its statistics taken from those bytes.

    Raises:
        ReferenceMismatchError: The dtype has no SACP counterpart, or a value is not finite.
    """
    import numpy

    array = tensor.detach().cpu().contiguous().numpy()
    if array.dtype.name not in K_WRITTEN_DTYPES:
        raise ReferenceMismatchError(f"'{name}' is {array.dtype.name}, which SACP cannot hold")
    dtype = K_WRITTEN_DTYPES[array.dtype.name]
    little_endian = numpy.dtype(dtype).newbyteorder("<")
    array = numpy.ascontiguousarray(array.reshape(array.shape or (1,)), dtype=little_endian)
    if not numpy.isfinite(array).all():
        raise ReferenceMismatchError(f"'{name}' holds a value that is not finite")
    record = SacpRecord(name, dtype, tuple(int(extent) for extent in array.shape), array.tobytes())
    return ExportedTensor(
        record=record,
        source=source,
        layout=layout,
        original_shape=tuple(int(extent) for extent in original_shape),
        minimum=float(array.min()),
        maximum=float(array.max()),
        mean=float(array.astype(numpy.float64).mean()),
    )


def apply_layout(tensor: torch.Tensor, layout: str) -> torch.Tensor:
    """Returns the tensor permuted from the reference layout into the layout SushiAI imports."""
    if layout in (K_LAYOUT_CONV, K_LAYOUT_NHWC):
        return tensor.permute(0, 2, 3, 1)
    if layout == K_LAYOUT_DEPTHWISE:
        return tensor.squeeze(1).permute(1, 2, 0)
    if layout == K_LAYOUT_ANCHOR_ROWS:
        return tensor.permute(0, 2, 1)
    return tensor


def export_tensor(
    name: str,
    tensor: torch.Tensor,
    source: str,
    layout: str = K_LAYOUT_AS_IS,
) -> ExportedTensor:
    """Returns a reference-layout tensor permuted into the named layout and ready to write."""
    return to_exported(name, apply_layout(tensor, layout), source, layout, tensor.shape)
