/**************************************************************************/
/* pair_losses.cpp                                                        */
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
 * @file pair_losses.cpp
 * @brief Emits InfoNCE and the SigLIP sigmoid loss.
 * @author Mustafa Garip
 */

#include <SushiAI/train/pair_losses.hpp>

#include <SushiAI/graph/traced.hpp>
#include <SushiAI/train/dense_losses.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            /** @brief Added to an excluded logit, so its softmax share is zero. */
            constexpr double K_EXCLUDED_LOGIT = -1e4;

            /** @brief Casts the [N, N] matrix @p given to the element type of @p logits. */
            [[nodiscard]] Graph::Traced as_logits(const Graph::GraphBuilder& builder,
                                                  Graph::ValueID given,
                                                  Graph::ValueID logits) noexcept
            {
                return builder.cast(given, builder.graph().value(logits).dtype);
            }
        } // namespace

        Result<Graph::ValueID> emit_info_nce(const Graph::GraphBuilder& builder,
                                             const ContrastiveMatrices& logits,
                                             Graph::ValueID positives,
                                             Graph::ValueID excluded) noexcept
        {
            const Graph::Traced hidden = builder.scale(
                as_logits(builder, excluded, logits.forward), K_EXCLUDED_LOGIT);
            const Graph::Traced targets = as_logits(builder, positives, logits.forward);
            const auto cross = [&builder, &hidden, &targets](Graph::ValueID matrix)
            {
                const Graph::Traced log_probs =
                    builder.log_softmax(builder.add(matrix, hidden));
                return emit_sum_of_elements(builder, builder.graph(),
                                            builder.mul(targets, log_probs));
            };

            const double rows =
                static_cast<double>(builder.graph().value(logits.forward).shape[0]);
            SA_TRY_ASSIGN(const Graph::ValueID loss,
                          builder.scale(builder.add(cross(logits.forward),
                                                    cross(logits.backward)),
                                        -0.5 / rows));
            return loss;
        }

        Result<Graph::ValueID> emit_sig_lip(const Graph::GraphBuilder& builder,
                                            const ContrastiveMatrices& logits,
                                            Graph::ValueID positives,
                                            Graph::ValueID excluded) noexcept
        {
            // z is +1 on a positive pair and -1 elsewhere.
            const Graph::Traced targets = as_logits(builder, positives, logits.forward);
            const Graph::Traced left_out = as_logits(builder, excluded, logits.forward);
            const Graph::Traced signs = builder.sub(
                builder.scale(targets, 2.0), builder.constant_like(targets, 1.0));
            const Graph::Traced weights =
                builder.sub(builder.constant_like(left_out, 1.0), left_out);
            const Graph::Traced terms = builder.mul(
                weights,
                builder.softplus(builder.mul(builder.scale(signs, -1.0), logits.forward)));

            const double rows =
                static_cast<double>(builder.graph().value(logits.forward).shape[0]);
            SA_TRY_ASSIGN(
                const Graph::ValueID loss,
                builder.scale(emit_sum_of_elements(builder, builder.graph(), terms),
                              1.0 / rows));
            return loss;
        }

    } // namespace Train
} // namespace SushiAI
