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

from sushicore.provision.config import K_DEFAULT_TOOLCHAIN
from sushicore.toolchain_tree import toolchain_base
from sushicore.tree_variants import TreeFeature, TreeVariants

from .distributed import K_DISTRIBUTED_VARIABLE
from .sanitizer import Sanitizer

#: The features a tree can be built with; each gives the tree a name of its own.
K_TREE_VARIANTS = TreeVariants((TreeFeature("distributed", K_DISTRIBUTED_VARIABLE),))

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
    """

    build_type: str
    sanitizer: Sanitizer | None = None
    distributed: bool = False
    toolchain: str = K_DEFAULT_TOOLCHAIN

    @property
    def features(self) -> tuple[str, ...]:
        """Returns the words of the features the tree is built with."""
        return ("distributed",) if self.distributed else ()

    def directory(self, root: Path) -> Path:
        """Returns the tree under *root*, ``build/<name>-<type>``."""
        name = K_SANITIZER_TREES.get(self.sanitizer, K_DEFAULT_TREE)
        return K_TREE_VARIANTS.directory(
            root, toolchain_base(name, self.toolchain), self.build_type, self.features)

    def build_command(self) -> str:
        """Returns the `sa build` command line that makes this tree."""
        return f"sa build {self._flags(())}"

    def clean_command(self) -> str:
        """Returns the `sa clean` command line that removes this tree."""
        return f"sa clean {self._flags(('--toolchain', self.toolchain))} --yes"

    def _flags(self, toolchain: tuple[str, ...]) -> str:
        """Returns the options that select this tree, with those of *toolchain* after the type."""
        words = ["--type", self.build_type, *toolchain]
        if self.sanitizer not in (None, Sanitizer.none):
            words += ["--sanitize", self.sanitizer.value]
        if self.distributed:
            words.append("--distributed")
        return " ".join(words)
