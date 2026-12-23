/**************************************************************************/
/* classification_report.hpp                                              */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                 SushiAI                                */
/*                 https://github.com/SushiSystems/SushiAI                */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/**************************************************************************/

/**
 * @file classification_report.hpp
 * @brief Declares the report of a classifier: its top-1 agreement and its calibration.
 * @author Mustafa Garip
 * @see applications/programs/source/inference.md for when calibration is reported.
 */

#pragma once

#include <filesystem>
#include <optional>
#include <string_view>

#include <SushiAI/failure/status.hpp>

#include "inference_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Prints the predicted classes of every sample, their agreement and calibration.
         * @param output The one output the model publishes, read as logits.
         * @param calibrated Where to write the weights with the temperature fitted here.
         * @param view_scoring Scores the views of `--tta`; null when the build has none.
         * @return Success; InvalidDescription for another output shape, a batch without labels,
         *         or a calibration or views that cannot run.
         */
        [[nodiscard]] Status report_classes(
            PreparedInference& run, std::string_view output,
            const std::optional<std::filesystem::path>& calibrated,
            ViewScoringFactory view_scoring);
    } // namespace Apps
} // namespace SushiAI
