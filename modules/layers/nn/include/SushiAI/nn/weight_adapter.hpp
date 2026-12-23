/**************************************************************************/
/* weight_adapter.hpp                                                     */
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
 * @file weight_adapter.hpp
 * @brief Declares the trainable change a layer can carry on its frozen weight.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>
#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/module.hpp>

namespace SushiAI
{
    namespace NN
    {
        class ModelState;
        class Trace;

        /** @brief Applies a layer's linear operator to x with a weight, without its bias. */
        using WeightProjection = std::function<Graph::Traced(Graph::ValueID x,
                                                             Graph::ValueID weight)>;

        /** @brief What a layer hands its adapter while it is traced. */
        struct AdaptedLayer
        {
            Graph::ValueID input = Graph::K_NO_VALUE;  /**< @brief The layer's input. */
            Graph::ValueID output = Graph::K_NO_VALUE; /**< @brief Its result, bias included. */
            Graph::ValueID bias = Graph::K_NO_VALUE;   /**< @brief Its [out] bias, if any. */
            Graph::ValueID weight = Graph::K_NO_VALUE; /**< @brief Its weight, [out, ...]. */
            StateLayout layout = StateLayout::Plain;   /**< @brief The weight's layout. */
            WeightProjection project;                  /**< @brief Its linear operator. */
        };

        /** @brief A trainable change to one frozen weight, such as a LoRA pair. */
        class WeightAdapter
        {
            public:
                virtual ~WeightAdapter() = default;

                /** @brief Returns a copy with parameters of its own. */
                [[nodiscard]] virtual std::unique_ptr<WeightAdapter> clone() const noexcept = 0;

                /**
                 * @brief Returns the layer's result with the adapter applied.
                 * @return The traced value, or the failure of a declaration or an emitter.
                 */
                [[nodiscard]] virtual Result<Graph::ValueID> apply(
                    const Trace& trace, const AdaptedLayer& layer) noexcept = 0;

                /** @brief Hands every parameter the adapter declared to @p visitor. */
                virtual void walk_state(std::string_view prefix,
                                        const StateVisitor& visitor) noexcept = 0;

                /**
                 * @brief Folds the adapter into the tensor of @p weight in @p state.
                 * @pre A trace declared the adapter and @p weight, and @p state holds both.
                 */
                [[nodiscard]] virtual Status merge_into(ModelState& state,
                                                        Graph::StateID weight) const noexcept = 0;

                /**
                 * @brief Reports whether apply() computes the layer's result itself, so the
                 *        layer traces no result of its own.
                 */
                [[nodiscard]] virtual bool replaces_output() const noexcept { return false; }
        };

    } // namespace NN
} // namespace SushiAI
