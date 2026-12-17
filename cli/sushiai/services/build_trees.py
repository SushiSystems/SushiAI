# build_trees.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Names the build tree of a build type, a sanitizer set and a feature set.

The reasoning is in cli/README.md under "services/build_trees.py".
"""

from __future__ import annotations

from pathlib import Path

from sushicore.tree_variants import TreeFeature, TreeVariants

from .distributed import K_DISTRIBUTED_VARIABLE
from .sanitizer import Sanitizer

#: The features a tree can be built with; each gives the tree a name of its own.
K_TREE_VARIANTS = TreeVariants((TreeFeature("distributed", K_DISTRIBUTED_VARIABLE),))


def tree_features(distributed: bool) -> tuple[str, ...]:
    """Returns the words of the features a command asked for."""
    return ("distributed",) if distributed else ()


#: The tree of a build without sanitizers.
K_DEFAULT_TREE = "default"

#: The tree each sanitizer set builds in; the set is fixed by the tree.
K_SANITIZER_TREES = {
    Sanitizer.address_undefined: "asan",
    Sanitizer.thread: "tsan",
}


def tree_name(sanitizer: Sanitizer | None) -> str:
    """Returns the name of the tree *sanitizer* builds in; none or None is the default tree."""
    return K_SANITIZER_TREES.get(sanitizer, K_DEFAULT_TREE) if sanitizer else K_DEFAULT_TREE


def build_dir(root: Path, build_type: str, sanitizer: Sanitizer | None = None,
              distributed: bool = False) -> Path:
    """Returns the build tree of *build_type*, *sanitizer* and *distributed* under *root*."""
    return K_TREE_VARIANTS.directory(root, tree_name(sanitizer), build_type,
                                     tree_features(distributed))
