# settings.py
# SushiAI - https://github.com/SushiSystems/SushiAI
# Copyright (c) 2026-present Mustafa Garip & Sushi Systems
# Licensed under the Apache License 2.0. See LICENSE.
"""Holds the settings of one repository that the shared checkers read.

SushiSkills' apply_settings.py adds the Sushi constants this file lacks and never overwrites one.
"""

from __future__ import annotations

K_TIER_ORDER: tuple[str, ...] = ("core", "layers", "vision", "language")
K_CLOSED = False
K_MACRO_PREFIXES: tuple[str, ...] = ("SA_", "SUSHIAI_")
K_DOMAIN_TIERS: tuple[str, ...] = ("vision", "language")
K_SAME_TIER_EDGES: frozenset[tuple[str, str]] = frozenset()
K_MODULE_FUNCTION = "sushiai_add_module"
K_PUBLIC_DEPENDS = "PUBLIC_DEPENDS"
K_PRIVATE_DEPENDS = "PRIVATE_DEPENDS"
K_INTERNAL_MARK = "INTERNAL"
K_PRIVATE_DEPENDS_ALSO: tuple[str, ...] = ()
K_LOG_PREFIX = "SA"
K_CONSOLE_PATHS: tuple[str, ...] = (
    "applications/",
    "cli/sushiai/services/",
    "modules/vision/darknet_forward_cases/",
    "modules/vision/darknet_training_cases/",
)
K_DESIGN_TOPICS = True
K_FOLDER_CEILING = 60
K_CLOSED_GRACE_DAYS = 0
K_ARCHIVE_UNTRACKED = True
K_TOOLING_PACKAGE = 'sushicore'
K_TOOLING_MINIMUM_VERSION = '0.32.0'
K_TOOLING_SIBLING_SOURCE = 'sushicore/source'
K_LICENSE_PROJECT = 'SushiAI'
K_LICENSE_HOLDER = 'Mustafa Garip & Sushi Systems'
K_LICENSE_COMPANY = 'Sushi Systems'
K_LICENSE_SITE = 'https://sushisystems.io'
K_LICENSE_OPEN_LINES = ('Licensed under the Apache License 2.0. See LICENSE.',)
K_LICENSE_CLOSED_LINES = ('All rights reserved. No licence is granted.',)
K_LICENSE_OPEN_BOX_LINES = ('Licensed under the Apache License, Version 2.0 (the "License"); you', 'may not use this file except in compliance with the License. You may', 'obtain a copy of the License at', '', '    https://www.apache.org/licenses/LICENSE-2.0', '', 'Unless required by applicable law or agreed to in writing, software', 'distributed under the License is distributed on an "AS IS" BASIS,', 'WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or', 'implied. See the License for the specific language governing', 'permissions and limitations under the License.')
K_LICENSE_FILE_LINES = {
    path: ("Licensed under the GNU Affero General Public License v3.0. See tools/reference/LICENSE-AGPL.txt.",)
    for path in (
        "tools/reference/export_ultralytics_detections.py",
        "tools/reference/export_yolo26_reference.py",
    )
}
K_LICENSE_CLOSED_BOX_LINES = ('All rights reserved.', '', 'This file is proprietary and confidential. No licence is granted.', 'Copying, modifying, distributing or using it, in whole or in part,', 'requires prior written permission from Sushi Systems.')
K_DOCS_FOLLOW_SINCE = '81f6b3cb39dc05842fdbb1ceedce29f1477fbb13'
K_LOGGER_MACRO_PREFIX = 'SL'
K_LOGGER_NAMESPACE = 'SushiLog'
K_LOGGER_C_PREFIX = 'sl_'
K_MODULE_MANIFEST = 'sushi-module.toml'
K_MODULE_DEPENDENCY_FILE = 'cli/sushistack.deps.toml'
K_MODULE_HEADINGS = ('## Standalone', '## With SushiHub')
K_MODULE_WORKSPACE_READ = '\\bhub (?:install|add|link|doctor|status|pin)\\b|SUSHISTACK_HOME|\\.sushistack\\b|workspace\\.toml'

# Umbrella rule: K_UMBRELLA_EXCLUDED holds the modules sushiai_check_umbrella skips (INTERNAL ones and profile).
K_UMBRELLA_HEADERS: tuple[str, ...] = (
    "modules/layers/umbrella/include/SushiAI/SushiAI.hpp",
    "modules/vision/umbrella/include/SushiAI/vision.hpp",
    "modules/language/umbrella/include/SushiAI/language.hpp",
)
K_UMBRELLA_INCLUDE_NAMES: tuple[str, ...] = (
    "SushiAI/SushiAI.hpp",
    "SushiAI/vision.hpp",
    "SushiAI/language.hpp",
    "SushiBLAS/SushiBLAS.hpp",
    "SushiRuntime/sushiruntime.hpp",
    "SushiRuntime/api/fluent.hpp",
    "SushiLog/SushiLog.hpp",
    "SushiProfiler/SushiProfiler.hpp",
)
K_UMBRELLA_USERS: tuple[str, ...] = (
    "applications/**",
    "tests/package/**",
    "tests/layers/umbrella/**",
    "tests/vision/umbrella/**",
    "tests/language/umbrella/**",
)
K_UMBRELLA_PUBLIC: tuple[str, ...] = ("modules/**/include/SushiAI/**/*.hpp",)
K_UMBRELLA_EXCLUDED: tuple[str, ...] = (
    "modules/core/darknet_reference/include/**",
    "modules/core/device_kernels/include/**",
    "modules/core/engine_fixture/include/**",
    "modules/core/failure_expectations/include/**",
    "modules/core/model_text/include/**",
    "modules/core/profile/include/**",
    "modules/core/profile_records/include/**",
    "modules/core/scratch_files/include/**",
    "modules/core/seeded_noise/include/**",
    "modules/core/tensor_values/include/**",
    "modules/language/decision_models/include/**",
    "modules/language/decoder_models/include/**",
    "modules/layers/classifier_objective/include/**",
    "modules/layers/layer_rows/include/**",
    "modules/layers/layer_traces/include/**",
    "modules/layers/reference_files/include/**",
    "modules/layers/sample_models/include/**",
    "modules/vision/darknet_forward_cases/include/**",
    "modules/vision/darknet_import_cases/include/**",
    "modules/vision/darknet_training_cases/include/**",
)

# The time limits of the testing skill, read by the time reader of sushicore.testing.
K_TEST_TIMES: dict[str, float] = {
    "small_test_s": 0.1,
    "medium_test_s": 5,
    "large_test_s": 30,
    "pre_merge_s": 600,
}
