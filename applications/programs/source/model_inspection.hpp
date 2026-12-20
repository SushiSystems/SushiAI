/**************************************************************************/
/* model_inspection.hpp                                                   */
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
 * @file model_inspection.hpp
 * @brief Declares the listing of a model's parameters and buffers `sushiai inspect` prints.
 * @author Mustafa Garip
 * @see applications/programs/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <vector>

#include <SushiRuntime/core/span.hpp>

#include <SushiAI/config/model_config.hpp>
#include <SushiAI/failure/result.hpp>
#include <SushiAI/nn/model_state.hpp>
#include <SushiAI/nn/node_registry.hpp>

namespace SushiAI
{
    namespace Apps
    {
        /** @brief Counts the tensors of one kind a model holds. */
        struct StateTotals
        {
            std::size_t tensors = 0;  /**< The tensors of the kind. */
            std::int64_t scalars = 0; /**< The elements of those tensors. */
            std::uint64_t bytes = 0;  /**< The bytes those elements take in their own types. */
        };

        /** @brief Holds the parameters and buffers of a model and the totals of each kind. */
        struct ModelInspection
        {
            std::vector<NN::StateEntry> entries; /**< Every record, in the order of the model. */
            StateTotals parameters;              /**< The totals of the learnable tensors. */
            StateTotals buffers;                 /**< The totals of the running tensors. */
        };

        /** @brief Returns the bytes the elements of @p entry take in its element type. */
        [[nodiscard]] std::uint64_t entry_bytes(const NN::StateEntry& entry) noexcept;

        /** @brief Copies @p entries into an inspection and totals each kind. */
        [[nodiscard]] ModelInspection total_state(SushiRuntime::span<const NN::StateEntry> entries);

        /**
         * @brief Builds the model of @p model_spec with no engine and lists its state.
         * @param registry The rows a type of @p model_spec may name.
         * @return The inspection, or the failure of the build or the trace.
         */
        [[nodiscard]] Result<ModelInspection> inspect_model(const NN::NodeRegistry& registry,
                                                            const Config::ModelSpec& model_spec);

        /** @brief Writes one line a record of @p inspection and the two lines of its totals. */
        void print_model_inspection(std::ostream& out, const ModelInspection& inspection);
    } // namespace Apps
} // namespace SushiAI
