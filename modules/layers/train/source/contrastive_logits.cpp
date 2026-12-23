/**************************************************************************/
/* contrastive_logits.cpp                                                 */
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
 * @file contrastive_logits.cpp
 * @brief Emits the similarity matrices and writes the pair matrices of a contrastive step.
 * @author Mustafa Garip
 */

#include <SushiAI/nn/unit_rows.hpp>
#include <SushiAI/train/contrastive_logits.hpp>

#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiRuntime/core/span.hpp>

#include <SushiAI/allocation/host_copy.hpp>
#include <SushiAI/dtype/dtype.hpp>
#include <SushiAI/graph/traced.hpp>
#include <SushiAI/seam/seam.hpp>

namespace SushiAI
{
    namespace Train
    {
        namespace
        {
            constexpr std::string_view K_POSITIVES_ROLE = "pair_positives";

            constexpr std::string_view K_EXCLUDED_ROLE = "pair_excluded";

        } // namespace

        ContrastiveLogits::ContrastiveLogits(std::int64_t batch,
                                             ContrastiveSources sources) noexcept
            : batch_(batch), sources_(std::move(sources))
        {

        }

        Status ContrastiveLogits::check(std::int64_t batch,
                                        const ContrastiveSources& sources) noexcept
        {
            const bool adjacent = sources.pairing == ContrastivePairing::Adjacent;
            SA_FAIL_IF(batch < 2 || (adjacent && batch % 2 != 0),
                       StatusCode::InvalidDescription,
                       "a contrastive batch needs at least 2 rows, an even count for adjacent "
                       "views; it holds {}",
                       batch);
            SA_FAIL_IF(adjacent && sources.partner.is_named(), StatusCode::InvalidDescription,
                       "adjacent views compare one output with itself; it takes no partner");
            SA_FAIL_IF(!adjacent && !sources.partner.is_named(), StatusCode::InvalidDescription,
                       "diagonal pairs compare two outputs; name 'partner_output'");
            SA_FAIL_IF(!(sources.temperature > 0.0), StatusCode::InvalidDescription,
                       "a temperature must be above 0; got {}", sources.temperature);
            return Status();
        }

        void ContrastiveLogits::declare(const Graph::GraphBuilder& builder,
                                        ObjectiveLeaves& leaves) const
        {
            const Shape square{batch_, batch_};
            leaves.add(K_POSITIVES_ROLE, builder.input(square, "pair_positives", DType::Float32));
            leaves.add(K_EXCLUDED_ROLE, builder.input(square, "pair_excluded", DType::Float32));
        }

        Result<Graph::ValueID> ContrastiveLogits::emit_unit_rows(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
            const ObjectiveOutput& selected) const
        {
            SA_TRY_ASSIGN(const Graph::ValueID embedding, selected.resolve(outputs));
            const Shape shape = builder.graph().value(embedding).shape;
            SA_FAIL_IF(shape.rank() != 2 || shape[0] != batch_, StatusCode::InvalidDescription,
                       "a contrastive embedding needs the shape [{}, D]; the output has {}",
                       batch_, shape.to_string());

            const DType dtype = builder.graph().value(embedding).dtype;
            const Graph::Traced x = builder.cast(
                embedding, dtype == DType::Half ? DType::Float32 : dtype);
            SA_TRY_ASSIGN(const Graph::ValueID unit, NN::unit_rows(builder, x, batch_));
            return unit;
        }

        Result<Graph::ValueID> ContrastiveLogits::emit_column(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
            const ObjectiveOutput& selected) const
        {
            SA_TRY_ASSIGN(const Graph::ValueID column, selected.resolve(outputs));
            const Shape shape = builder.graph().value(column).shape;
            SA_FAIL_IF(shape != (Shape{batch_, 1}), StatusCode::InvalidDescription,
                       "a logit scale or bias needs the shape [{}, 1]; the output has {}",
                       batch_, shape.to_string());

            SA_TRY_ASSIGN(const Graph::ValueID vector,
                          builder.reshape(column, Shape{batch_}));
            return vector;
        }

        Result<Graph::ValueID> ContrastiveLogits::emit_direction(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs,
            Graph::ValueID left, Graph::ValueID right) const
        {
            Graph::Traced logits = builder.matmul(left, right, false, true);
            const DType dtype = builder.graph().value(left).dtype;
            if (sources_.scale.is_named())
            {
                SA_TRY_ASSIGN(const Graph::ValueID scale,
                              emit_column(builder, outputs, sources_.scale));
                logits = builder.broadcast_mul(logits, builder.cast(scale, dtype),
                                               Graph::BroadcastSide::Leading);
            }
            else
            {
                logits = builder.scale(logits, 1.0 / sources_.temperature);
            }

            if (sources_.bias.is_named())
            {
                SA_TRY_ASSIGN(const Graph::ValueID bias,
                              emit_column(builder, outputs, sources_.bias));
                logits = builder.broadcast_add(logits, builder.cast(bias, dtype),
                                               Graph::BroadcastSide::Leading);
            }
            else if (sources_.constant_bias != 0.0)
            {
                logits = builder.add(logits,
                                     builder.constant_like(logits, sources_.constant_bias));
            }

            SA_TRY_ASSIGN(const Graph::ValueID matrix, logits);
            return matrix;
        }

        Result<ContrastiveMatrices> ContrastiveLogits::emit(
            const Graph::GraphBuilder& builder, const NN::ModelOutputs& outputs) const
        {
            SA_TRY_ASSIGN(const Graph::ValueID anchor,
                          emit_unit_rows(builder, outputs, sources_.anchor));
            Graph::ValueID partner = anchor;
            if (sources_.pairing == ContrastivePairing::Diagonal)
            {
                SA_TRY_ASSIGN(partner, emit_unit_rows(builder, outputs, sources_.partner));
            }

            ContrastiveMatrices matrices;
            SA_TRY_ASSIGN(matrices.forward, emit_direction(builder, outputs, anchor, partner));
            SA_TRY_ASSIGN(matrices.backward, emit_direction(builder, outputs, partner, anchor));
            return matrices;
        }

        Status ContrastiveLogits::feed(const ObjectiveLeaves& leaves,
                                       Graph::TensorPool& pool) const
        {
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const positives,
                          find_leaf_tensor(leaves, K_POSITIVES_ROLE, pool));
            SA_TRY_ASSIGN(SushiBLAS::Tensor* const excluded,
                          find_leaf_tensor(leaves, K_EXCLUDED_ROLE, pool));

            return SushiAI::Detail::guard(SushiAI::Detail::SeamPhase::Allocate, [&]() -> Status
            {
                const std::size_t count = static_cast<std::size_t>(batch_ * batch_);
                std::vector<double> paired(count, 0.0);
                std::vector<double> left_out(count, 0.0);
                for (std::int64_t row = 0; row < batch_; ++row)
                {
                    paired[static_cast<std::size_t>(row * batch_ + partner_of(row))] = 1.0;
                    for (std::int64_t column = 0; column < batch_; ++column)
                    {
                        left_out[static_cast<std::size_t>(row * batch_ + column)] =
                            is_excluded(row, column) ? 1.0 : 0.0;
                    }
                }

                SA_TRY(write_reals(*positives, paired));
                return write_reals(*excluded, left_out);
            });
        }

        std::int64_t ContrastiveLogits::partner_of(std::int64_t row) const noexcept
        {
            return sources_.pairing == ContrastivePairing::Adjacent ? (row ^ 1) : row;
        }

        bool ContrastiveLogits::is_excluded(std::int64_t row,
                                            std::int64_t column) const noexcept
        {
            return sources_.pairing == ContrastivePairing::Adjacent && row == column;
        }

    } // namespace Train
} // namespace SushiAI
