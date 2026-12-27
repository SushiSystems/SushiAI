# test_reference_files.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the manifest and the file bytes of the reference scripts, the parts that need no torch."""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference.reference_files import (  # noqa: E402
    ExportedTensor,
    ReferenceFile,
    build_manifest,
    encode_files,
)
from reference.sacp_file import SacpRecord  # noqa: E402


def _float_record(name: str, shape: tuple[int, ...], values: list[float]) -> SacpRecord:
    """Returns a float32 record holding the values in order."""
    return SacpRecord(name, "float32", shape, struct.pack(f"<{len(values)}f", *values))


def _reference_file(name: str, record: SacpRecord) -> ReferenceFile:
    """Returns a one-tensor reference file around the record."""
    tensor = ExportedTensor(record, "source.py:1 (f)", "as_is", record.shape, 1.0, 6.0, 3.5)
    return ReferenceFile(name, (tensor,), {"mode": "eval"})


class ManifestTest(unittest.TestCase):
    """Checks what the manifest records of each file."""

    K_TEST_SIZE = "small"

    def test_manifest_records_digest_size_and_tensor(self) -> None:
        """Checks one file entry against the bytes it describes."""
        files = [_reference_file("forward.sacp", _float_record("x", (2,), [1.0, 6.0]))]
        payloads = encode_files(files)
        manifest = json.loads(build_manifest({"seed": 3}, files, payloads))
        entry = manifest["files"][0]

        self.assertEqual(manifest["format_version"], 1)
        self.assertEqual(manifest["seed"], 3)
        self.assertEqual(entry["sha256"], hashlib.sha256(payloads["forward.sacp"]).hexdigest())
        self.assertEqual(entry["size_bytes"], len(payloads["forward.sacp"]))
        self.assertEqual(entry["location"], "fixture_folder")
        self.assertEqual(entry["tensors"][0]["shape"], [2])
        self.assertEqual(entry["tensors"][0]["max"], 6.0)

    def test_a_file_written_outside_the_fixture_folders_is_named_external(self) -> None:
        """Checks the location the manifest records for a file the caller names as external."""
        files = [_reference_file("weights.sushi", _float_record("w", (1,), [1.0]))]
        manifest = build_manifest({}, files, encode_files(files), frozenset({"weights.sushi"}))
        self.assertEqual(json.loads(manifest)["files"][0]["location"], "external")


if __name__ == "__main__":
    unittest.main()
