/**************************************************************************/
/* adapter_checkpoint.hpp                                                 */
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
 * @file adapter_checkpoint.hpp
 * @brief Declares the files and the merge of attached weight adapters.
 * @author Mustafa Garip
 */

#pragma once

#include <filesystem>

#include <SushiAI/failure/status.hpp>

namespace SushiAI
{
    namespace NN
    {
        class ModelGraph;
        class ModelState;
    } // namespace NN

    namespace IO
    {
        /**
         * @brief Writes the entries weight adapters declared in @p state, and no other.
         * @return Success; InvalidDescription when @p state holds no adapter entry, or
         *         InvalidFile when the file cannot be written.
         */
        [[nodiscard]] Status save_adapter_checkpoint(const std::filesystem::path& path,
                                                     NN::ModelState& state) noexcept;

        /**
         * @brief Loads a file that supplies every adapter entry of @p state.
         * @return Success; Incompatible for a record that matches no entry or an adapter
         *         entry left unsupplied, or the failure of reading the file.
         */
        [[nodiscard]] Status load_adapter_checkpoint(const std::filesystem::path& path,
                                                     NN::ModelState& state) noexcept;

        /**
         * @brief Writes every entry no weight adapter declared, as a plain model reads them.
         * @return Success, or InvalidFile when the file cannot be written.
         */
        [[nodiscard]] Status save_base_checkpoint(const std::filesystem::path& path,
                                                  NN::ModelState& state) noexcept;

        /**
         * @brief Folds every attached adapter of @p model into the weights in @p state.
         * @pre A trace declared the adapters of @p model, and @p state is its state.
         * @return Success; InvalidDescription when no adapter is attached, or the failure of
         *         one merge.
         */
        [[nodiscard]] Status merge_adapters(NN::ModelGraph& model, NN::ModelState& state) noexcept;

    } // namespace IO
} // namespace SushiAI
