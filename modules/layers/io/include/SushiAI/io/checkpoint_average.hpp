/**************************************************************************/
/* checkpoint_average.hpp                                                 */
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
 * @file checkpoint_average.hpp
 * @brief Declares average_checkpoints, which writes the uniform mean of several checkpoints.
 * @author Mustafa Garip
 * @see modules/layers/io/README.md, "The mean of several checkpoints".
 */

#pragma once

#include <cstddef>
#include <filesystem>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/failure/result.hpp>

namespace SushiAI
{
    namespace IO
    {
        /** @brief Holds what one mean of checkpoints wrote. */
        struct AverageReport
        {
            /** @brief Holds how many files the mean was taken over. */
            std::size_t files = 0;
            /** @brief Holds how many records hold the mean of their elements. */
            std::size_t averaged = 0;
            /** @brief Holds how many integer records were taken from the first file. */
            std::size_t copied = 0;
        };

        /**
         * @brief Writes the uniform mean of the model states of several checkpoints.
         * @param inputs The checkpoints; their run-state sections are not read.
         * @param output The file of the mean, which holds model state and no run state.
         * @return The report; InvalidDescription for no input; FileNotFound; Incompatible,
         *         naming the file and the record, for files that disagree on a record;
         *         Unsupported for a half or complex record; InvalidFile.
         */
        [[nodiscard]] Result<AverageReport> average_checkpoints(
            SushiRuntime::span<const std::filesystem::path> inputs,
            const std::filesystem::path& output) noexcept;

    } // namespace IO
} // namespace SushiAI
