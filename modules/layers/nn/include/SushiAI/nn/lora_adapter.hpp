/**************************************************************************/
/* lora_adapter.hpp                                                       */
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
 * @file lora_adapter.hpp
 * @brief Declares the low-rank adapter of Hu et al. and its rank-stabilised scale.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/nn/adapter_options.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/weight_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        /**
         * @brief Adds s * B(A(dropout(x))) to a layer's projection, A shaped as its weight.
         *
         * The parameters are "lora_a", [rank, ...], and "lora_b", [out, rank]; B starts at zero.
         */
        class LoraAdapter final : public WeightAdapter
        {
            public:
                /** @brief Builds the adapter of @p options, which check_adapter_options passed. */
                explicit LoraAdapter(const AdapterOptions& options) noexcept;

                [[nodiscard]] std::unique_ptr<WeightAdapter> clone() const noexcept override;

                [[nodiscard]] Result<Graph::ValueID> apply(
                    const Trace& trace, const AdaptedLayer& layer) noexcept override;

                void walk_state(std::string_view prefix,
                                const StateVisitor& visitor) noexcept override;

                [[nodiscard]] Status merge_into(ModelState& state,
                                                Graph::StateID weight) const noexcept override;

                /**
                 * @brief Traces s * B A, shaped as the weight @p layer names.
                 * @pre apply() declared the pair in the graph of @p builder.
                 */
                [[nodiscard]] Graph::Traced weight_change(
                    const Graph::GraphBuilder& builder,
                    const AdaptedLayer& layer) const noexcept;

            private:
                /** @brief Declares A and B beside a weight of @p shape and returns their ids. */
                [[nodiscard]] Status declare(const Graph::GraphBuilder& builder,
                                             const AdaptedLayer& layer, Graph::ValueID& down,
                                             Graph::ValueID& up) noexcept;

                AdapterOptions options_;

                Parameter down_{};

                Parameter up_{};
        };

    } // namespace NN
} // namespace SushiAI
