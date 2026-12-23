/**************************************************************************/
/* checkpoint_annotations.hpp                                             */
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
 * @file checkpoint_annotations.hpp
 * @brief Declares the reading and writing of the annotations of a checkpoint.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>
#include <string_view>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_format.hpp>

namespace SushiAI
{
    namespace IO
    {
        /** @brief Names the annotation that holds the temperature logits are divided by. */
        inline constexpr std::string_view K_TEMPERATURE_ANNOTATION = "calibration.temperature";

        /**
         * @brief Returns the annotations of a checkpoint without reading a tensor.
         * @return The annotations, none for a file before version 3, or InvalidFile.
         */
        [[nodiscard]] Result<std::vector<CheckpointAnnotation>> read_checkpoint_annotations(
            const std::filesystem::path& path) noexcept;

        /**
         * @brief Writes a copy of @p input whose annotations include @p annotations.
         * @param input A checkpoint of any version this build reads.
         * @param output The file to write, which may be @p input.
         * @param annotations Replace those of the same name; every other one is kept.
         * @return Success, or what reading @p input or writing @p output refuses.
         */
        [[nodiscard]] Status annotate_checkpoint(
            const std::filesystem::path& input, const std::filesystem::path& output,
            SushiRuntime::span<const CheckpointAnnotation> annotations) noexcept;
    } // namespace IO
} // namespace SushiAI
