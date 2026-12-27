# build_trees.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the build tree a command works in: one per build type, sanitizers, features and toolchain.

The reasoning is in cli/README.md under "services/build_trees.py".
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from sushicore.build_purpose import Purpose, PurposeSwitch
from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from sushicore.toolchain_tree import toolchain_base
from sushicore.tree_variants import TreeFeature, TreeVariants

from .distributed import K_DISTRIBUTED_VARIABLE
from .sanitizer import Sanitizer

#: How CMake hears that a build is given away, and the libraries whose packages follow it.
K_PURPOSE_SWITCH = PurposeSwitch("SA_ANY_MACHINE", ("sushiruntime", "sushiblas"))

#: The word of the tree built with the distribution module.
K_DISTRIBUTED_WORD = "distributed"

#: The features a tree can be built with; each gives the tree a name of its own.
K_TREE_VARIANTS = TreeVariants((TreeFeature(K_DISTRIBUTED_WORD, K_DISTRIBUTED_VARIABLE),
                                K_PURPOSE_SWITCH.feature))

#: The tree of a build without sanitizers.
K_DEFAULT_TREE = "default"

#: The tree each sanitizer set builds in; the set is fixed by the tree.
K_SANITIZER_TREES = {
    Sanitizer.address_undefined: "asan",
    Sanitizer.thread: "tsan",
}


@dataclass(frozen=True, slots=True)
class TreeChoice:
    """Identifies one build tree by what it is built as.

    Attributes:
        build_type: The build type, such as ``release``.
        sanitizer: The sanitizer set; none and None are the plain tree.
        distributed: Whether the tree is built with the distribution module.
        toolchain: The SYCL toolchain of the tree, which the settings choose.
        purpose: The machines the tree is built for.
    """

    build_type: str
    sanitizer: Sanitizer | None = None
    distributed: bool = False
    toolchain: str = K_DEFAULT_TOOLCHAIN
    purpose: Purpose = Purpose.THIS_MACHINE

    @property
    def features(self) -> tuple[str, ...]:
        """Returns the words of the features the tree is built with."""
        distributed = (K_DISTRIBUTED_WORD,) if self.distributed else ()
        return (*distributed, *K_PURPOSE_SWITCH.words(self.purpose))

    def directory(self, root: Path) -> Path:
        """Returns the tree under *root*, ``build/<name>-<type>``."""
        name = K_SANITIZER_TREES.get(self.sanitizer, K_DEFAULT_TREE)
        return K_TREE_VARIANTS.directory(
            root, toolchain_base(name, self.toolchain), self.build_type, self.features)

    def build_command(self) -> str:
        """Returns the `sa build` command line that makes this tree."""
        return " ".join(["sa build", *self._filter(), *K_TREE_VARIANTS.build_flags(self.features)])

    def clean_command(self) -> str:
        """Returns the `sa clean` command line that removes this tree."""
        return " ".join(["sa clean", *self._filter("--toolchain", self.toolchain),
                         *K_TREE_VARIANTS.clean_flags(self.features), "--yes"])

    def _filter(self, *toolchain: str) -> list[str]:
        """Returns the options `build` and `clean` share, *toolchain*'s after the type."""
        words = ["--type", self.build_type, *toolchain]
        if self.sanitizer not in (None, Sanitizer.none):
            words += ["--sanitize", self.sanitizer.value]
        return words
