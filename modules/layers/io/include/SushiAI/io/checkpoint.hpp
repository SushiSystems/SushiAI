/**************************************************************************/
/* checkpoint.hpp                                                         */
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
 * @file checkpoint.hpp
 * @brief Declares checkpoint save and load over a model state, and the record of a tensor.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiAI/shape/shape.hpp>
#include <SushiAI/shape/tensor_shape.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/io/checkpoint_format.hpp>
#include <SushiAI/io/import_weights.hpp>
#include <SushiAI/nn/model_state.hpp>

namespace SushiAI
{
    namespace IO
    {
        namespace Detail
        {
            /**
             * @brief Describes @p tensor as a checkpoint record called @p name.
             * @param name The dotted parameter name.
             * @param tensor The tensor to describe.
             * @return The record.
             */
            inline TensorRecord record_for(const std::string& name,
                                           const SushiBLAS::Tensor& tensor)
            {
                TensorRecord record;
                record.name = name;
                record.dtype = tensor.dtype;
                record.shape = shape_of(tensor);
                return record;
            }
        }

        /**
         * @brief Writes every entry of a model state to disk, with no run-state section.
         * @param path Target filesystem path for the checkpoint.
         * @param state The tensors to write, in the order the state lists them.
         * @pre The tasks that wrote @p state have run.
         * @return Success, or InvalidFile when the file cannot be written.
         */
        [[nodiscard]] Status save_checkpoint(const std::filesystem::path& path,
                                             NN::ModelState& state) noexcept;

        /**
         * @brief Loads the model state of a checkpoint held in memory, strictly in both directions.
         * @param bytes The checkpoint file; its run-state section is not read.
         * @param origin Names the bytes in a message, usually the path they came from.
         * @param state Supplied whole; adapter entries may all be left out and keep their values.
         * @return Success, or the failure of import_weights() with no rename rule.
         */
        [[nodiscard]] Status load_checkpoint(SushiRuntime::span<const std::uint8_t> bytes,
                                             std::string_view origin,
                                             NN::ModelState& state) noexcept;

        /**
         * @brief Loads the model state of a checkpoint, strictly in both directions.
         * @param path Checkpoint path to read from disk; its run-state section is not read.
         * @param state Supplied whole; adapter entries may all be left out and keep their values.
         * @param fresh Name patterns with '*' of entries that keep their values, read from no
         *        record; a pattern matching no entry is InvalidDescription.
         * @return Success, or the failure of import_weights() with no rename rule.
         */
        [[nodiscard]] Status load_checkpoint(
            const std::filesystem::path& path, NN::ModelState& state,
            SushiRuntime::span<const std::string> fresh = {}) noexcept;

    } // namespace IO
} // namespace SushiAI
