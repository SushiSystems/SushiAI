# sacp_file.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Encodes tensors as a SACP file, SushiAI's checkpoint container.

The layout is in tools/reference/README.md, section "SACP layout as written".
"""

from __future__ import annotations

import functools
import struct
from collections.abc import Sequence
from dataclasses import dataclass

from reference.export_error import ExportError

K_SACP_MAGIC = 0x50434153
K_SACP_VERSION = 3
K_SACP_RUN_STATE_COUNT = 0
K_SACP_ANNOTATION_COUNT = 0
K_SACP_MAX_TENSOR_COUNT = 4096
K_SACP_MAX_NAME_LENGTH = 256
K_SACP_MAX_RANK = 6
K_SACP_DTYPES = {
    "half": (0, 2),
    "float32": (1, 4),
    "float64": (2, 8),
    "complex32": (3, 8),
    "complex64": (4, 16),
    "int32": (5, 4),
    "int64": (6, 8),
}


class SacpFormatError(ExportError):
    """Reports a record the SACP format cannot hold."""


@dataclass(frozen=True, slots=True)
class SacpRecord:
    """Holds one tensor as the SACP format stores it."""

    name: str
    dtype: str
    shape: tuple[int, ...]
    payload: bytes


def encode_sacp(records: Sequence[SacpRecord]) -> bytes:
    """Returns the bytes of a version 3 SACP file holding the records in order.

    The header is the magic, the version, the model-state record count, a run-state record
    count of 0 and an annotation count of 0, so the file is model state alone.

    Raises:
        SacpFormatError: A record breaks a bound of the format, or a name repeats.
    """
    if len(records) > K_SACP_MAX_TENSOR_COUNT:
        raise SacpFormatError(f"{len(records)} tensors; a file holds {K_SACP_MAX_TENSOR_COUNT}")
    chunks = [
        struct.pack(
            "<IIIII",
            K_SACP_MAGIC,
            K_SACP_VERSION,
            len(records),
            K_SACP_RUN_STATE_COUNT,
            K_SACP_ANNOTATION_COUNT,
        ),
    ]
    seen: set[str] = set()
    for record in records:
        if record.name in seen:
            raise SacpFormatError(f"'{record.name}' is written twice")
        seen.add(record.name)
        chunks.append(_encode_record(record))
    return b"".join(chunks)


def _encode_record(record: SacpRecord) -> bytes:
    """Returns one record's header and payload as bytes."""
    name = record.name.encode("utf-8")
    if len(name) > K_SACP_MAX_NAME_LENGTH:
        raise SacpFormatError(f"'{record.name[:32]}...' exceeds {K_SACP_MAX_NAME_LENGTH} bytes")
    if record.dtype not in K_SACP_DTYPES:
        raise SacpFormatError(f"'{record.name}' has dtype '{record.dtype}', which SACP lacks")
    if len(record.shape) > K_SACP_MAX_RANK:
        raise SacpFormatError(f"'{record.name}' has rank {len(record.shape)} > {K_SACP_MAX_RANK}")
    if any(extent <= 0 for extent in record.shape):
        raise SacpFormatError(f"'{record.name}' has a non-positive extent in {record.shape}")
    code, size = K_SACP_DTYPES[record.dtype]
    expected = size * functools.reduce(lambda count, extent: count * extent, record.shape, 1)
    if len(record.payload) != expected:
        raise SacpFormatError(
            f"'{record.name}' carries {len(record.payload)} payload bytes; "
            f"its shape needs {expected}",
        )
    header = struct.pack("<I", len(name)) + name + struct.pack("<II", code, len(record.shape))
    return header + struct.pack(f"<{len(record.shape)}q", *record.shape) + record.payload
