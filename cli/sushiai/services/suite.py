# suite.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the suites of `sa test --label` and the tests each selects."""

from __future__ import annotations

import enum

from sushicore.testing import TestLabel


class Suite(str, enum.Enum):
    """Names what `--label` takes: a size, a group of sizes, or the package check."""

    small = "small"
    medium = "medium"
    large = "large"
    quarantined = "quarantined"
    gating = "gating"   # small and medium, leaving the quarantined out
    all = "all"         # every CTest test, which leaves the package check out
    package = "package"


#: The CTest labels of each suite; `all` and `package` are branches of the test command.
K_SUITE_LABELS = {
    Suite.small: (TestLabel.SMALL,),
    Suite.medium: (TestLabel.MEDIUM,),
    Suite.large: (TestLabel.LARGE,),
    Suite.quarantined: (TestLabel.QUARANTINED,),
    Suite.gating: (),  # no label: the shared default, small and medium without the quarantined
}

#: The pytest marker expression of each suite of the CLI's own tests.
K_CLI_MARKERS = {
    Suite.small: "small",
    Suite.medium: "medium",
    Suite.large: "large",
    Suite.quarantined: "quarantined",
    Suite.gating: "(small or medium) and not quarantined",
}
