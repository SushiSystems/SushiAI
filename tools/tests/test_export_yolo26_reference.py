# test_export_yolo26_reference.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Tests the torch-free parts of the YOLO26 reference exporter.

Covers the layout rule, the feature map names, the placement of the files and the running-variance
candidates.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reference.export_error import ReferenceMismatchError  # noqa: E402
from reference.export_yolo26_reference import (  # noqa: E402
    K_DETECT_FIXTURES,
    K_FIXTURE_CEILING_BYTES,
    K_REGISTRATION_FIXTURES,
    FixtureTooLargeError,
    blend_running_statistic,
    check_fixture_ceiling,
    classify_layout,
    count_per_channel,
    name_feature_map,
    place_reference_files,
    scale_batch_variance,
    select_matching_candidate,
    write_reference_files,
)
from reference.reference_files import (  # noqa: E402
    K_LAYOUT_CONV,
    K_LAYOUT_DEPTHWISE,
    K_LAYOUT_UNSPECIFIED,
    K_LAYOUT_VECTOR,
)

K_HEAD_ROWS = (16, 19, 22)
K_TESTS = Path("tests")
K_EXTERNAL = Path("external")


class ClassifyLayoutTest(unittest.TestCase):
    """Checks the layout assigned to each kind of state-dict tensor."""

    K_TEST_SIZE = "small"

    def test_classify_names_each_kind_the_spec_covers(self) -> None:
        """Checks dense and depthwise weights and the five per-channel vectors."""
        rows = (
            ("Conv2d", "weight", 1, (16, 3, 3, 3), K_LAYOUT_CONV),
            ("Conv2d", "weight", 64, (64, 1, 3, 3), K_LAYOUT_DEPTHWISE),
            ("Conv2d", "bias", 1, (80,), K_LAYOUT_VECTOR),
            ("BatchNorm2d", "weight", 1, (16,), K_LAYOUT_VECTOR),
            ("BatchNorm2d", "bias", 1, (16,), K_LAYOUT_VECTOR),
            ("BatchNorm2d", "running_mean", 1, (16,), K_LAYOUT_VECTOR),
            ("BatchNorm2d", "running_var", 1, (16,), K_LAYOUT_VECTOR),
        )
        for module, leaf, groups, shape, expected in rows:
            with self.subTest(module=module, leaf=leaf, groups=groups):
                self.assertEqual(classify_layout(module, leaf, groups, shape), expected)

    def test_classify_leaves_other_kinds_unspecified(self) -> None:
        """Checks a grouped weight that is not depthwise and a tensor of another module."""
        self.assertEqual(classify_layout("Conv2d", "weight", 2, (8, 4, 3, 3)), K_LAYOUT_UNSPECIFIED)
        self.assertEqual(classify_layout("Linear", "weight", 1, (10, 4)), K_LAYOUT_UNSPECIFIED)
        self.assertEqual(classify_layout("DFL", "weight", 1, (1, 16, 1, 1)), K_LAYOUT_UNSPECIFIED)


class FeatureMapNameTest(unittest.TestCase):
    """Checks the names of the captured row outputs."""

    K_TEST_SIZE = "small"

    def test_name_numbers_a_head_row_by_its_level(self) -> None:
        """Checks that a row the head reads is named after its position among the head's rows."""
        self.assertEqual(name_feature_map(16, K_HEAD_ROWS), "features.level0")
        self.assertEqual(name_feature_map(22, K_HEAD_ROWS), "features.level2")

    def test_name_numbers_another_row_by_its_index(self) -> None:
        """Checks that a row the head does not read carries its own index."""
        self.assertEqual(name_feature_map(9, K_HEAD_ROWS), "features.row9")

    def test_captured_rows_name_six_maps(self) -> None:
        """Checks the six captured rows of YOLO26, whose head reads rows 16, 19 and 22."""
        rows = (
            (9, "features.row9"),
            (10, "features.row10"),
            (16, "features.level0"),
            (19, "features.level1"),
            (21, "features.row21"),
            (22, "features.level2"),
        )
        for row, expected in rows:
            with self.subTest(row=row):
                self.assertEqual(name_feature_map(row, K_HEAD_ROWS), expected)


class PlacementTest(unittest.TestCase):
    """Checks where the files are placed and how much one folder may hold."""

    K_TEST_SIZE = "small"

    def test_places_each_file_in_the_fixture_folders_of_its_owners(self) -> None:
        """Checks that forward.sacp lands in two fixture folders and the manifest in one."""
        targets = place_reference_files(["forward.sacp", "loss.sacp", "MANIFEST.json"], K_TESTS, None)
        self.assertEqual(
            targets,
            [
                ("forward.sacp", K_TESTS / K_DETECT_FIXTURES / "forward.sacp"),
                ("forward.sacp", K_TESTS / K_REGISTRATION_FIXTURES / "forward.sacp"),
                ("loss.sacp", K_TESTS / K_DETECT_FIXTURES / "loss.sacp"),
                ("MANIFEST.json", K_TESTS / K_REGISTRATION_FIXTURES / "MANIFEST.json"),
            ],
        )

    def test_places_weights_in_the_external_directory(self) -> None:
        """Checks that only weights.sushi leaves the fixture folders."""
        targets = place_reference_files(["weights.sushi", "input.sacp"], K_TESTS, K_EXTERNAL)
        self.assertEqual(
            targets,
            [
                ("input.sacp", K_TESTS / K_REGISTRATION_FIXTURES / "input.sacp"),
                ("weights.sushi", K_EXTERNAL / "weights.sushi"),
            ],
        )

    def test_refuses_an_output_above_the_ceiling(self) -> None:
        """Checks that a fixture folder holding more than the ceiling is refused."""
        targets = place_reference_files(["forward.sacp"], K_TESTS, None)
        sizes = {"forward.sacp": K_FIXTURE_CEILING_BYTES + 1}
        with self.assertRaises(FixtureTooLargeError):
            check_fixture_ceiling(targets, sizes, K_TESTS)

    def test_accepts_an_output_at_the_ceiling(self) -> None:
        """Checks that a fixture folder holding exactly the ceiling passes."""
        targets = place_reference_files(["forward.sacp"], K_TESTS, None)
        check_fixture_ceiling(targets, {"forward.sacp": K_FIXTURE_CEILING_BYTES}, K_TESTS)


class WriteReferenceFilesTest(unittest.TestCase):
    """Checks what the writer puts on disk."""

    K_TEST_SIZE = "medium"

    def test_write_puts_each_file_in_the_fixture_folders_of_its_owners(self) -> None:
        """Checks the files that land in each fixture folder."""
        payloads = {"forward.sacp": b"forward", "loss.sacp": b"loss"}
        with tempfile.TemporaryDirectory() as folder:
            tests = Path(folder)
            write_reference_files(payloads, "{}", tests, None)
            detect = sorted(path.name for path in (tests / K_DETECT_FIXTURES).iterdir())
            registration = sorted(path.name for path in (tests / K_REGISTRATION_FIXTURES).iterdir())
            self.assertEqual(detect, ["forward.sacp", "loss.sacp"])
            self.assertEqual(registration, ["MANIFEST.json", "forward.sacp"])

    def test_write_puts_weights_in_the_external_directory(self) -> None:
        """Checks that weights.sushi is written to the external directory with its bytes."""
        payloads = {"weights.sushi": b"weights"}
        with tempfile.TemporaryDirectory() as folder:
            tests, external = Path(folder) / "tests", Path(folder) / "external"
            write_reference_files(payloads, "{}", tests, external)
            self.assertEqual((external / "weights.sushi").read_bytes(), payloads["weights.sushi"])

    def test_write_refuses_an_output_above_the_ceiling_and_writes_nothing(self) -> None:
        """Checks that nothing is written when the output directory would pass the ceiling."""
        payloads = {"forward.sacp": b"\x00" * (K_FIXTURE_CEILING_BYTES + 1)}
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FixtureTooLargeError):
                write_reference_files(payloads, "{}", Path(folder) / "out", None)
            self.assertFalse((Path(folder) / "out").exists())


class RunningVarianceCandidateTest(unittest.TestCase):
    """Checks the arithmetic of the two running-variance candidates and the choice between them."""

    K_TEST_SIZE = "small"

    def test_count_multiplies_batch_height_and_width(self) -> None:
        """Checks that the channel extent of an NCHW shape stays out of the count."""
        self.assertEqual(count_per_channel((2, 3, 2, 2)), 8)
        self.assertEqual(count_per_channel((1, 128, 20, 20)), 400)

    def test_scale_is_one_biased_and_count_over_count_less_one_unbiased(self) -> None:
        """Checks both factors at a count of 8."""
        self.assertEqual(scale_batch_variance("biased", 8), 1.0)
        self.assertEqual(scale_batch_variance("unbiased", 8), 8 / 7)

    def test_scale_rejects_a_single_value(self) -> None:
        """Checks that a count with no unbiased variance is refused for either candidate."""
        for candidate in ("biased", "unbiased"):
            with self.subTest(candidate=candidate), self.assertRaises(ReferenceMismatchError):
                scale_batch_variance(candidate, 1)

    def test_blend_weights_the_batch_by_momentum_and_scale(self) -> None:
        """Checks one update against its value worked by hand; every operand is exact in binary."""
        self.assertEqual(blend_running_statistic(2.0, 4.0, 0.25, 1.0), 2.5)
        self.assertEqual(blend_running_statistic(2.0, 4.0, 0.25, 2.0), 3.5)

    def test_select_returns_the_only_candidate_within_tolerance(self) -> None:
        """Checks that the far candidate loses and a difference equal to the tolerance passes."""
        differences = {"biased": 3.0e-3, "unbiased": 1.0e-7}
        self.assertEqual(select_matching_candidate(differences, 1.0e-7), "unbiased")

    def test_select_rejects_no_match(self) -> None:
        """Checks that a tolerance below both differences ends the export."""
        differences = {"biased": 2.0e-7, "unbiased": 1.0e-7}
        with self.assertRaises(ReferenceMismatchError):
            select_matching_candidate(differences, 5.0e-8)

    def test_select_rejects_two_matches(self) -> None:
        """Checks that a tolerance above both differences ends the export."""
        differences = {"biased": 2.0e-7, "unbiased": 1.0e-7}
        with self.assertRaises(ReferenceMismatchError):
            select_matching_candidate(differences, 1.0e-6)


if __name__ == "__main__":
    unittest.main()
