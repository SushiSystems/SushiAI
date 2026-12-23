/**************************************************************************/
/* token_pool.cpp                                                         */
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
 * @file token_pool.cpp
 * @brief Implements the trace, the shape rule and the model-file row of TokenPool.
 * @author Mustafa Garip
 */

#include <SushiAI/vision/blocks/token_pool.hpp>

#include <utility>
#include <SushiAI/failure/status.hpp>
#include <SushiAI/graph/builder.hpp>
#include "block_attributes.hpp"
#include "token_axes.hpp"
#include "transformer_attributes.hpp"

namespace SushiAI
{
    namespace Vision::Blocks
    {
        namespace
        {
            /** @brief Lists every key a "token_pool" row accepts. */
            constexpr std::string_view K_TOKEN_POOL_KEYS[] = {Detail::K_REGISTERS_KEY};

            /** @brief Traces the mean, or returns why the sequence does not fit. */
            [[nodiscard]] Result<Graph::ValueID> trace_mean(const TokenPool& layer,
                                                            const NN::Trace& trace,
                                                            Graph::ValueID x)
            {
                const Graph::GraphBuilder& builder = trace.builder();
                const Shape shape = builder.graph().value(x).shape;
                SA_FAIL_IF(shape.rank() != 3 || layer.registers < 0 ||
                               shape[1] <= layer.registers,
                           StatusCode::InvalidDescription,
                           "TokenPool needs a [N, T, D] input with more than {} tokens; got {}",
                           layer.registers, shape.to_string());

                const std::int64_t patches = shape[1] - layer.registers;
                SA_TRY_ASSIGN(const Graph::ValueID columns, Detail::swap_token_axes(builder, x));
                SA_TRY_ASSIGN(const Graph::ValueID kept,
                              Detail::slice_columns(builder, columns, layer.registers, patches));
                SA_TRY_ASSIGN(const Graph::ValueID total,
                              builder.sum_along(kept, Shape{shape[0], shape[2]},
                                                Graph::BroadcastSide::Leading));
                SA_TRY_ASSIGN(const Graph::ValueID mean,
                              builder.scale(total, 1.0 / static_cast<double>(patches)));

                return mean;
            }
        } // namespace

        Graph::ValueID TokenPool::forward(const NN::Trace& trace, Graph::ValueID x) noexcept
        {
            return trace.value_or_fail(trace_mean(*this, trace, x), x);
        }

        Result<Shape> TokenPool::output_shape(const Shape& input) const noexcept
        {
            SA_FAIL_IF(input.rank() != 2 || input[0] <= registers, StatusCode::InvalidDescription,
                       "TokenPool needs a [T, D] sample with more than {} tokens; got {}",
                       registers, input.to_string());

            return Shape{input[1]};
        }

        Result<std::unique_ptr<NN::Node>> make_token_pool_node(NN::ShapeSpan inputs,
                                                               const Config::Value& attributes,
                                                               std::string_view context) noexcept
        {
            SA_TRY(Detail::reject_unknown_keys(attributes, Detail::KeySpan(K_TOKEN_POOL_KEYS),
                                               context));
            SA_FAIL_IF(inputs.size() != 1 || inputs[0].rank() != 2, StatusCode::InvalidDescription,
                       "{} reads one [tokens, width] input, but it was given {} inputs of another "
                       "shape",
                       context, inputs.size());

            TokenPool layer;
            SA_TRY_ASSIGN(layer.registers,
                          Detail::read_count_or(attributes, Detail::K_REGISTERS_KEY, context, 0));
            SA_TRY(layer.output_shape(inputs[0]).status());

            return Detail::wrap_block(std::move(layer), inputs[0]);
        }
    } // namespace Vision::Blocks
} // namespace SushiAI
