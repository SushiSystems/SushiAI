/**************************************************************************/
/* inference_program.hpp                                                  */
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
 * @file inference_program.hpp
 * @brief Declares the assembly `sushiai inference` runs once it holds the parsed files.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "inference_program.hpp".
 */

#pragma once

#include <filesystem>
#include <optional>
#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/status.hpp>
#include "inference_preparation.hpp"
#include "inference_run.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /**
         * @brief Evaluates a checkpoint over a dataset and prints its report.
         * @param detection Thresholds; @p comparison scores truth; @p views are `--tta`.
         * @param calibrated Where a classifier writes its weights with a fitted temperature.
         * @param hooks The changes to the build, such as the rounding of a quantised run.
         * @param precision The policy of `--precision`; null keeps the model file's type.
         * @return Success, or the first failure.
         */
        [[nodiscard]] Status run_inference_file(const std::filesystem::path& model_path,
                                                const std::filesystem::path& checkpoint_path,
                                                const Config::ModelSpec& model_spec,
                                                const Config::DataSpec& data_spec,
                                                ExecutionBackend& backend,
                                                const Config::DetectionSettings& detection = {},
                                                Comparison comparison = Comparison::WithTruth,
                                                const std::optional<std::filesystem::path>&
                                                    calibrated = std::nullopt,
                                                const InferenceHooks& hooks = {},
                                                const std::optional<AugmentedViews>& views =
                                                    std::nullopt,
                                                const Graph::PrecisionPolicy* precision = nullptr);
    } // namespace Apps
} // namespace SushiAI
