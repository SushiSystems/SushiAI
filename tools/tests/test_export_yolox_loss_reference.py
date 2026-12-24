# test_export_yolox_loss_reference.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the torch-free parts of the YOLOX loss reference exporter.

Covers the two forms of the fixed truth. The run under PyTorch is not tested here: it needs
`yolox` 0.3.0, and the C++ test that reads its file proves it.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference.export_yolox_loss_reference import padded_truth, yolox_labels  # noqa: E402

K_TRUTH = (((2, 10.0, 20.0, 4.0, 8.0), (0, 30.0, 40.0, 10.0, 6.0)), ((1, 5.0, 5.0, 2.0, 2.0),), ())


class PaddedTruthTest(unittest.TestCase):
    """Checks the truth as SushiAI reads it."""

    K_TEST_SIZE = "small"

    def test_boxes_are_corners_padded_to_the_longest_image(self) -> None:
        """Checks a centre and size against its corners, and a padding row."""
        truth = padded_truth(K_TRUTH)

        self.assertEqual(truth.corners[0][0], [8.0, 16.0, 12.0, 24.0])
        self.assertEqual(truth.corners[1], [[4.0, 4.0, 6.0, 6.0], [0.0, 0.0, 0.0, 0.0]])

    def test_validity_marks_the_rows_that_hold_a_box(self) -> None:
        """Checks the classes and the validity of an image without a box."""
        truth = padded_truth(K_TRUTH)

        self.assertEqual(truth.classes, [[2, 0], [1, 0], [0, 0]])
        self.assertEqual(truth.valid, [[1, 1], [1, 0], [0, 0]])


class YoloxLabelsTest(unittest.TestCase):
    """Checks the truth as YOLOX reads it."""

    K_TEST_SIZE = "small"

    def test_rows_are_class_centre_size_and_zeros_pad(self) -> None:
        """Checks a row with a box and the rows of an image without one."""
        labels = yolox_labels(K_TRUTH)

        self.assertEqual(labels[0][0], [2.0, 10.0, 20.0, 4.0, 8.0])
        self.assertEqual(labels[2], [[0.0] * 5, [0.0] * 5])


if __name__ == "__main__":
    unittest.main()
