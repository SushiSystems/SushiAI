/**************************************************************************/
/* checkpoint_mean.cpp                                                    */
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
 * @file checkpoint_mean.cpp
 * @brief Defines the command line of `sushiai average` and the write of its mean.
 * @author Mustafa Garip
 */

#include "checkpoint_mean.hpp"

#include <cstddef>
#include <filesystem>
#include <string_view>
#include <system_error>
#include <vector>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_average.hpp>
#include <SushiAI/io/imported_model_writer.hpp>

#include "command_line.hpp"

namespace SushiAI
{
    namespace Apps
    {
        namespace
        {
            /** @brief Lists the flags of `sushiai average`. */
            constexpr FlagRule K_FLAGS[] = {{"--force", {}, {}}, {"--output", "-o", "file"}};
        } // namespace

        Result<CheckpointMeanRequest> read_checkpoint_mean_request(
            SushiRuntime::span<const std::string_view> arguments)
        {
            const CommandSyntax syntax{"average", K_CHECKPOINT_MEAN_USAGE_LINE, K_FLAGS};
            SA_TRY_ASSIGN(const std::vector<CommandWord> words,
                          read_command_line(arguments, syntax));
            CheckpointMeanRequest request;
            for (const CommandWord& word : words)
            {
                if (word.flag == "--force")
                    request.existing = IO::ExistingFiles::Replace;
                else if (word.flag == "--output")
                    request.output = word.text;
                else
                    request.inputs.emplace_back(word.text);
            }

            SA_FAIL_IF(request.inputs.empty(), StatusCode::InvalidDescription,
                       "no checkpoint was given; {}", K_CHECKPOINT_MEAN_USAGE_LINE);
            SA_FAIL_IF(request.output.empty(), StatusCode::InvalidDescription,
                       "no output file was given; {}", K_CHECKPOINT_MEAN_USAGE_LINE);
            return request;
        }

        Result<IO::AverageReport> write_checkpoint_mean(const CheckpointMeanRequest& request)
        {
            std::error_code ignored;
            SA_FAIL_IF(request.existing == IO::ExistingFiles::Refuse
                           && std::filesystem::exists(request.output, ignored),
                       StatusCode::Incompatible,
                       "'{}' exists already, and the mean was not told to replace it",
                       request.output.string());

            const std::filesystem::path folder = request.output.parent_path();
            if (!folder.empty())
            {
                std::error_code failure;
                std::filesystem::create_directories(folder, failure);
                SA_FAIL_IF(failure, StatusCode::InvalidFile, "could not create '{}': {}",
                           folder.string(), failure.message());
            }

            return IO::average_checkpoints(
                SushiRuntime::span<const std::filesystem::path>(request.inputs.data(),
                                                                request.inputs.size()),
                request.output);
        }

    } // namespace Apps
} // namespace SushiAI
