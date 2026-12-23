/**************************************************************************/
/* fake_quant_adapter.hpp                                                 */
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
 * @file fake_quant_adapter.hpp
 * @brief Declares the adapter that makes a layer fake quantise its weight and input.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <string_view>

#include <SushiAI/failure/result.hpp>
#include <SushiAI/graph/builder.hpp>
#include <SushiAI/nn/fake_quant_options.hpp>
#include <SushiAI/nn/module.hpp>
#include <SushiAI/nn/weight_adapter.hpp>

namespace SushiAI
{
    namespace NN
    {
        /**
         * @class FakeQuantAdapter
         * @brief Computes a layer's operator over its fake quantised weight and input.
         *
         * The weight takes a symmetric grid, one scale per output or per tensor; the input a
         * symmetric or offset grid with one scale. Scales are state entries of the adapter, so a
         * plain checkpoint loads with them unfitted.
         */
        class FakeQuantAdapter final : public WeightAdapter
        {
            public:
                /** @brief Builds the adapter of @p options, which passed their check. */
                explicit FakeQuantAdapter(const FakeQuantOptions& options) noexcept;

                [[nodiscard]] std::unique_ptr<WeightAdapter> clone() const noexcept override;

                [[nodiscard]] Result<Graph::ValueID> apply(
                    const Trace& trace, const AdaptedLayer& layer) noexcept override;

                void walk_state(std::string_view prefix,
                                const StateVisitor& visitor) noexcept override;

                /** @brief Writes the weight rounded onto its grid into the weight's tensor. */
                [[nodiscard]] Status merge_into(ModelState& state,
                                                Graph::StateID weight) const noexcept override;

                [[nodiscard]] bool replaces_output() const noexcept override;

                /**
                 * @brief Writes the scales that cover the weight and an input of @p low to
                 *        @p high.
                 * @pre A trace declared the adapter, and @p state holds it and @p weight.
                 */
                [[nodiscard]] Status fit_scales(ModelState& state, Graph::StateID weight,
                                                double low, double high) noexcept;

                /**
                 * @brief Reports whether every scale in @p state is non-zero.
                 * @pre A trace declared the adapter, and @p state holds it.
                 */
                [[nodiscard]] Result<bool> fitted(ModelState& state) const noexcept;

                /** @brief Returns the numbers the adapter was built from. */
                [[nodiscard]] const FakeQuantOptions& options() const noexcept;

            private:
                /** @brief Declares the scales of @p layer and returns the weight's. */
                [[nodiscard]] Status declare(const Graph::GraphBuilder& builder,
                                             const AdaptedLayer& layer, Graph::ValueID& weight,
                                             Graph::ValueID& input) noexcept;

                /** @brief Traces the input grid over @p x with the scale @p scale. */
                [[nodiscard]] Graph::Traced quantize_input(const Graph::GraphBuilder& builder,
                                                           Graph::ValueID x,
                                                           Graph::ValueID scale) noexcept;

                FakeQuantOptions options_;

                Parameter weight_scale_{};

                Parameter input_scale_{};

                Parameter input_offset_{};

                bool trailing_channels_ = false;
        };

    } // namespace NN
} // namespace SushiAI
