/**************************************************************************/
/* pruning_run.hpp                                                        */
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
 * @file pruning_run.hpp
 * @brief Declares what `sushiai prune` reads from its command line and does.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/imported_model_writer.hpp>

#include "registries.hpp"

namespace SushiAI
{
    class ExecutionBackend;

    namespace Apps
    {
        /** @brief Holds the usage line a refused command line of `sushiai prune` quotes. */
        inline constexpr std::string_view K_PRUNE_USAGE_LINE =
            "usage: sushiai prune <model.json> <weights.sushi> --sparsity <share> "
            "--output <directory> [--training <train.json>] [--batches <n>] "
            "[--stage <k> --stages <n>] [--force]";

        /** @brief Holds what the command line of one `sushiai prune` states. */
        struct PruneRequest
        {
            std::filesystem::path model;    /**< The model file to narrow. */
            std::filesystem::path weights;  /**< Its weights. */
            std::filesystem::path output;   /**< The folder of the narrowed files. */
            std::filesystem::path training; /**< Ranks channels by Taylor on its data. */
            double sparsity = 0.0;          /**< The share of each group's channels dropped. */
            std::int64_t batches = 8;       /**< The batches a Taylor ranking reads. */
            std::int64_t stage = 1;         /**< The stage of a cubic schedule. */
            std::int64_t stages = 1;        /**< The stages of the schedule. */
            IO::ExistingFiles existing = IO::ExistingFiles::Refuse; /**< For output files. */
        };

        /** @brief Names what one group held and what it keeps. */
        struct PrunedRow
        {
            std::size_t row = 0;      /**< The producer row. */
            std::int64_t before = 0;  /**< Its channels before. */
            std::int64_t after = 0;   /**< Its channels after. */
        };

        /** @brief Holds what a pruning wrote. */
        struct PruneReport
        {
            std::vector<PrunedRow> rows; /**< One per group. */
            std::filesystem::path model; /**< The narrowed model file. */
            std::filesystem::path weights; /**< Its weights. */
        };

        /**
         * @brief Reads the words behind the program name into a request.
         * @return The request, or InvalidDescription quoting the usage line.
         */
        [[nodiscard]] Result<PruneRequest> read_prune_request(
            SushiRuntime::span<const std::string_view> arguments);

        /**
         * @brief Drops the lowest ranked channels of @p request's model and writes the result.
         *
         * Without a training file the rank is the weight's norm; with one it is |w dL/dw|
         * summed over its first batches.
         * @param backend Runs the backward passes of a Taylor ranking.
         * @return What was kept, or the failure of a file, a graph or a copy.
         */
        [[nodiscard]] Result<PruneReport> prune_model(const PruneRequest& request,
                                                      const Registries& registries,
                                                      ExecutionBackend& backend);
    } // namespace Apps
} // namespace SushiAI
