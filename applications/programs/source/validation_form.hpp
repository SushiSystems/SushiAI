/**************************************************************************/
/* validation_form.hpp                                                    */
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
 * @file validation_form.hpp
 * @brief Declares ValidationForm, how the run of one kind measures its validation data.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "The life of a run".
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/config/train_config.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    class ExecutionBackend;

    namespace Optim
    {
        class EvaluationWeights;
    } // namespace Optim

    namespace Train
    {
        class Objective;
    } // namespace Train

    namespace Apps
    {
        struct Registries;
        class TrainingSetup;
        class ValidationPass;

        /** @brief Holds what a validation pass is built from; each outlives the pass. */
        struct ValidationContext
        {
            /** @brief The rows the data block is built from. */
            const Registries& registries;

            /** @brief The training file; its "validation" is stated. */
            const Config::TrainSpec& spec;

            /** @brief The parsed model file the training file names. */
            const Config::ModelSpec& model_spec;

            /** @brief The backend the pass runs on. */
            ExecutionBackend& backend;

            /** @brief The setup whose state the pass evaluates. */
            TrainingSetup& setup;

            /** @brief Puts the averaged weights in for a pass; null evaluates the trained. */
            Optim::EvaluationWeights* weights;
        };

        /** @brief States how a run validates: what it measures and how its pass is built. */
        struct ValidationForm
        {
            /** @brief Returns the names of the metrics a pass of this form reports. */
            SushiRuntime::span<const std::string_view> (*metric_names)(
                const Train::Objective& objective) = nullptr;

            /** @brief Builds the pass; null for a run that cannot validate. */
            Result<std::unique_ptr<ValidationPass>> (*make)(const ValidationContext& context) =
                nullptr;
        };
    } // namespace Apps
} // namespace SushiAI
