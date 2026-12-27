# test_sacp_file.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the SACP encoder of the reference scripts, which needs no torch."""

from __future__ import annotations

import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference.sacp_file import (  # noqa: E402
    K_SACP_MAX_NAME_LENGTH,
    K_SACP_MAX_RANK,
    SacpFormatError,
    SacpRecord,
    encode_sacp,
)


def _float_record(name: str, shape: tuple[int, ...], values: list[float]) -> SacpRecord:
    """Returns a float32 record holding the values in order."""
    return SacpRecord(name, "float32", shape, struct.pack(f"<{len(values)}f", *values))


class EncodeSacpTest(unittest.TestCase):
    """Checks the bytes of an encoded file against the layout the C++ reader parses."""

    K_TEST_SIZE = "small"

    def test_encode_writes_header_then_records_in_order(self) -> None:
        """Checks every field of a two-record file at its byte offset."""
        first = _float_record("a.weight", (2, 3), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        second = SacpRecord("idx", "int64", (2,), struct.pack("<2q", 7, -1))
        data = encode_sacp([first, second])

        self.assertEqual(data[:4], b"SACP")
        self.assertEqual(struct.unpack_from("<IIIII", data, 0), (0x50434153, 3, 2, 0, 0))
        self.assertEqual(struct.unpack_from("<I", data, 20), (8,))
        self.assertEqual(data[24:32], b"a.weight")
        self.assertEqual(struct.unpack_from("<II", data, 32), (1, 2))
        self.assertEqual(struct.unpack_from("<2q", data, 40), (2, 3))
        self.assertEqual(struct.unpack_from("<6f", data, 56), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0))
        self.assertEqual(struct.unpack_from("<I", data, 80), (3,))
        self.assertEqual(data[84:87], b"idx")
        self.assertEqual(struct.unpack_from("<II", data, 87), (6, 1))
        self.assertEqual(struct.unpack_from("<q", data, 95), (2,))
        self.assertEqual(struct.unpack_from("<2q", data, 103), (7, -1))
        self.assertEqual(len(data), 119)

    def test_encode_writes_int32_with_its_code(self) -> None:
        """Checks the dtype code of an int32 record."""
        data = encode_sacp([SacpRecord("m", "int32", (1,), struct.pack("<i", 1))])
        self.assertEqual(struct.unpack_from("<II", data, 25), (5, 1))

    def test_encode_rejects_payload_of_wrong_size(self) -> None:
        """Checks that a payload shorter than the shape needs is refused."""
        with self.assertRaises(SacpFormatError):
            encode_sacp([SacpRecord("a", "float32", (2, 2), b"\x00" * 12)])

    def test_encode_rejects_unknown_dtype(self) -> None:
        """Checks that a dtype outside the format is refused."""
        with self.assertRaises(SacpFormatError):
            encode_sacp([SacpRecord("a", "bool", (1,), b"\x00")])

    def test_encode_rejects_non_positive_extent(self) -> None:
        """Checks that a zero extent is refused."""
        with self.assertRaises(SacpFormatError):
            encode_sacp([SacpRecord("a", "float32", (0,), b"")])

    def test_encode_rejects_rank_above_limit(self) -> None:
        """Checks that a rank past the reader's limit is refused."""
        shape = (1,) * (K_SACP_MAX_RANK + 1)
        with self.assertRaises(SacpFormatError):
            encode_sacp([SacpRecord("a", "float32", shape, b"\x00" * 4)])

    def test_encode_rejects_name_above_limit(self) -> None:
        """Checks that a name past the reader's limit is refused."""
        name = "n" * (K_SACP_MAX_NAME_LENGTH + 1)
        with self.assertRaises(SacpFormatError):
            encode_sacp([_float_record(name, (1,), [0.0])])

    def test_encode_rejects_repeated_name(self) -> None:
        """Checks that two records under one name are refused."""
        record = _float_record("a", (1,), [0.0])
        with self.assertRaises(SacpFormatError):
            encode_sacp([record, record])


if __name__ == "__main__":
    unittest.main()
