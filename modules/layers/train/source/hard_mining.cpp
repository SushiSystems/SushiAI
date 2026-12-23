/**************************************************************************/
/* hard_mining.cpp                                                        */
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
 * @file hard_mining.cpp
 * @brief Implements the mean over the hardest rows by a bisected threshold.
 * @author Mustafa Garip
 */

#include <SushiAI/train/hard_mining.hpp>

#include <SushiAI/train/dense_losses.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Halvings of the threshold's range; 48 reach float precision. */
            constexpr int K_THRESHOLD_HALVINGS = 48;

            /** @brief The smallest total weight the mean divides by. */
            constexpr double K_SMALLEST_WEIGHT = 1e-12;

            /** @brief Keeps a rounded count of rows from asking for one row too many. */
            constexpr double K_COUNT_MARGIN = 1e-6;
        } // namespace

        Graph::Traced emit_hardest_mean(const Graph::GraphBuilder& builder,
                                        const Graph::Graph& graph, Graph::ValueID losses,
                                        Graph::ValueID weights, double keep_fraction) noexcept
        {
            const Graph::Traced rows = builder.stop_gradient(losses);
            const Graph::Traced weight = weights == Graph::K_NO_VALUE
                ? builder.constant_like(rows, 1.0)
                : builder.stop_gradient(weights);
            const Graph::Traced valid = builder.sub(
                builder.constant_like(weight, 1.0),
                builder.less_equal(weight, builder.constant_like(weight, 0.0)));
            const Graph::Traced ranked = builder.mul(rows, valid);
            const Graph::Traced wanted = builder.scale(
                emit_sum_of_elements(builder, graph, valid),
                keep_fraction * (1.0 - K_COUNT_MARGIN));

            // The largest threshold at least `wanted` rows reach is the last kept loss.
            Graph::Traced low = builder.constant_like(wanted, 0.0);
            Graph::Traced high = emit_sum_of_elements(builder, graph, ranked);
            const Graph::Traced ones = builder.constant_like(ranked, 1.0);
            for (int halving = 0; halving < K_THRESHOLD_HALVINGS; ++halving)
            {
                const Graph::Traced middle = builder.scale(builder.add(low, high), 0.5);
                const Graph::Traced reached = emit_sum_of_elements(
                    builder, graph,
                    builder.less_equal(builder.dynamic_scale(ones, middle), ranked));
                const Graph::Traced enough = builder.less_equal(wanted, reached);
                low = builder.select(enough, middle, low);
                high = builder.select(enough, high, middle);
            }

            const Graph::Traced kept = builder.mul(
                builder.less_equal(builder.dynamic_scale(ones, low), ranked), weight);
            const Graph::Traced total =
                emit_sum_of_elements(builder, graph, builder.mul(kept, losses));
            const Graph::Traced share = builder.maximum(
                emit_sum_of_elements(builder, graph, kept),
                builder.constant_like(wanted, K_SMALLEST_WEIGHT));

            return builder.div(total, share);
        }

    } // namespace Train
} // namespace SushiAI
