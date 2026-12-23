/**************************************************************************/
/* training_inspection.hpp                                                */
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
 * @file training_inspection.hpp
 * @brief Declares the dry run of a training file that `sushiai inspect training` prints.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <SushiAI/config/train_config.hpp>
#include <SushiAI/execution/execution_backend.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/train/objective_context.hpp>

#include "fusion_summary.hpp"
#include "model_inspection.hpp"
#include "run_footprint.hpp"

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds what the dry run of a training file found. */
        struct TrainingInspection
        {
            ModelInspection model;                   /**< The state of the model. */
            RunFootprint footprint;                  /**< The bytes the run holds. */
            std::vector<Train::OutputShape> outputs; /**< What the model publishes. */
            std::string objective;                   /**< The objective's name. */
            std::string data;                        /**< The data and its batches. */
            std::string precision;                   /**< The precision the graph is built in. */
            std::string average;                     /**< The average of the weights, if any. */
            bool fusion_enabled = false;             /**< Whether the fusion pass ran. */
            std::size_t nodes_before = 0;            /**< The nodes of the graph before it. */
            std::size_t nodes_after = 0;             /**< The nodes of the graph behind it. */
            std::vector<FusedCount> fused;           /**< The chains that became one node. */
            std::vector<DeclineCount> declined;      /**< The chains that were refused. */
            std::string reuse_note;                  /**< Why no arena overlaps a buffer. */
            std::string size_note;                   /**< Why the run may hold more memory. */
        };

        /**
         * @brief Returns the file a dry run builds from @p spec: the same run with no metric
         *        sink opened and no weights or checkpoint read.
         */
        [[nodiscard]] Config::TrainSpec inspected_spec(const Config::TrainSpec& spec);

        /**
         * @brief Checks that @p spec is a file a dry run can build, before anything is built.
         * @return Unsupported for a file with a cluster section, or what
         *         Config::check_start() refuses.
         */
        [[nodiscard]] Status check_inspected_file(std::string_view origin,
                                                  const Config::TrainSpec& spec);

        /**
         * @brief Builds the run of @p spec on @p backend, as `sushiai train` builds it, and
         *        reports its state, its graph and its bytes without running a step.
         * @param origin What names the file in a message.
         * @return The inspection, or the first failure of the file, of a build or of a keeper.
         */
        [[nodiscard]] Result<TrainingInspection> inspect_training_file(
            std::string_view origin, const Config::TrainSpec& spec, ExecutionBackend& backend);

        /**
         * @brief Writes the report of @p inspection.
         * @param budget The bytes the run may hold; when stated, the report says by how much
         *        the run is under or over it and, when over, what the file may change.
         */
        void print_training_inspection(std::ostream& out, std::string_view origin,
                                       const Config::TrainSpec& spec,
                                       const TrainingInspection& inspection,
                                       std::optional<std::uint64_t> budget);
    } // namespace Apps
} // namespace SushiAI
