/**************************************************************************/
/* checkpoint_mean.hpp                                                    */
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
 * @file checkpoint_mean.hpp
 * @brief Declares the request of `sushiai average` and what carries it out.
 * @author Mustafa Garip
 * @see applications/programs/README.md, "average.cpp".
 */

#pragma once

#include <filesystem>
#include <string_view>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/io/checkpoint_average.hpp>
#include <SushiAI/io/imported_model_writer.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Holds the usage line a refused command line of `sushiai average` quotes. */
        inline constexpr std::string_view K_CHECKPOINT_MEAN_USAGE_LINE =
            "usage: sushiai average <checkpoint.sushi>... --output <file.sushi> [--force]";

        /** @brief Holds what the command line of one `sushiai average` states. */
        struct CheckpointMeanRequest
        {
            /** @brief The checkpoints the mean is taken over, in the order given. */
            std::vector<std::filesystem::path> inputs;
            /** @brief The checkpoint to write. */
            std::filesystem::path output;
            /** @brief Whether an output file that exists is refused or replaced. */
            IO::ExistingFiles existing = IO::ExistingFiles::Refuse;
        };

        /**
         * @brief Reads the words behind the program name into a request.
         * @return The request; InvalidDescription quoting the usage line for no checkpoint, no
         *         output, an output flag without a value or one given twice.
         */
        [[nodiscard]] Result<CheckpointMeanRequest> read_checkpoint_mean_request(
            SushiRuntime::span<const std::string_view> arguments);

        /**
         * @brief Writes the mean of the checkpoints of @p request, creating the output's folder.
         * @return The report; Incompatible for an output that exists under Refuse; InvalidFile
         *         for a folder that cannot be created; or what IO::average_checkpoints refuses.
         */
        [[nodiscard]] Result<IO::AverageReport> write_checkpoint_mean(
            const CheckpointMeanRequest& request);

    } // namespace Apps
} // namespace SushiAI
